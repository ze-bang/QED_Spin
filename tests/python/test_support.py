"""qed.support: the support/1 answer for spin_model/1 model files.

Every example of the reader's library gets a well-formed answer; every "can" is a call that runs
(the named engine on a small cluster of the model); every "cannot" gives the reason
qed.from_spin_model gives; the symmetry blocks the memory estimate counts are the engine's.
The tests that need the reader skip when spin_model is not importable, or fail if REQUIRE_SPIN_MODEL is set.
"""

import importlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

qed = pytest.importorskip("qed")

from test_model_file import OTHER_SPINS, SPIN_HALF, needs_reader, sm, small  # noqa: E402

from qed._support import SPECTRUM_LEVELS, TASKS, Sectors  # noqa: E402

ENGINES = {
    "ground_state": {"eigs"},
    "spectrum": {"spectrum", "eigs"},
    "thermodynamics": {"exact", "ftlm", "mtpq"},
    "dynamics": {"dynamics"},
}


def _names() -> list:
    return [] if sm is None else list(sm.examples.names())


def check_schema(a: dict, model) -> None:
    """The support/1 shape (fixed 2026-12-09): the required fields, all six tasks, and the rules
    tying can, engine, cost and reasons together."""
    assert a["schema"] == "support/1" and a["code"] == "QED_Spin"
    assert a["version"] == qed.__version__ and isinstance(a["commit"], str) and a["commit"]
    assert re.fullmatch("[0-9a-f]{64}", a["model_hash"]) and a["model_hash"] == model.hash
    assert a["spin_model_version"] == sm.__version__
    assert list(a["tasks"]) == list(TASKS)
    for task, t in a["tasks"].items():
        assert set(t) >= {"can", "engine", "cost", "reasons"} and isinstance(t["can"], bool)
        assert all(isinstance(r, str) and r for r in t["reasons"])
        if t["can"]:
            assert t["reasons"] == [] and t["engine"] in ENGINES[task]
            c = t["cost"]
            assert c["core_hours"] is None
            assert set(c) == {"core_hours", "memory_gb"} and 0 < c["memory_gb"] and math.isfinite(c["memory_gb"])
        else:
            assert t["reasons"] and t["engine"] is None and t["cost"] is None
        for verdict in t.get("engines", {}).values():
            assert set(verdict) == {"can", "reason"} and verdict["can"] == (verdict["reason"] == "")
    json.dumps(a)  # plain JSON


def run_engine(m, task: str, engine: str) -> None:
    """The call a "can" names, on the model as read: it must run and give finite numbers."""
    if task == "ground_state":
        r = m.run(qed.eigs, 1, vectors=True)
        assert len(r.energies) == 1 and np.isfinite(r.energies[0])
        r.vectors()
    elif task == "spectrum":
        r = m.run(qed.spectrum) if engine == "spectrum" else m.run(qed.eigs, per_block=SPECTRUM_LEVELS)
        assert len(r.energies) and np.all(np.isfinite(r.energies))
    elif task == "thermodynamics":
        r = m.run(qed.thermal, [0.5, 2.0], method=engine, samples=4, seed=7)
        assert np.all(np.isfinite(r.E)) and np.all(np.isfinite(r.C))
    elif task == "dynamics":
        probe = qed.Operator.product(m.n_sites, "z", [0], 1.0)
        r = m.run(qed.dynamics, probe, [0.0, 0.5, 1.0])
        assert np.all(np.isfinite(r.S))
    else:
        raise AssertionError(task)


# ---- every example ------------------------------------------------------------------------------------------
@needs_reader
@pytest.mark.parametrize("name", _names())
def test_every_example_gets_a_well_formed_answer(name):
    doc = sm.examples.document(name)
    a = qed.support(doc)
    check_schema(a, sm.load(doc))
    assert not a["tasks"]["quench"]["can"] and not a["tasks"]["classical_order"]["can"]
    assert a == qed.support(sm.load(doc))  # a document and its expanded model give the same answer


@needs_reader
@pytest.mark.parametrize("name", SPIN_HALF)
def test_every_can_is_a_call_that_runs(name):
    model = small(name)
    m = qed.from_spin_model(model)
    a = qed.support(model)
    check_schema(a, model)
    for task in ENGINES:
        t = a["tasks"][task]
        assert t["can"], (name, task, t["reasons"])
        run_engine(m, task, t["engine"])
        for engine, verdict in t.get("engines", {}).items():
            if verdict["can"] and engine != t["engine"]:
                run_engine(m, task, engine)


@needs_reader
@pytest.mark.parametrize("name", OTHER_SPINS)
def test_other_spins_get_the_reason_from_spin_model(name):
    doc = sm.examples.document(name)
    with pytest.raises(qed.errors.Unsupported) as refusal:
        qed.from_spin_model(doc)
    a = qed.support(doc)
    check_schema(a, sm.load(doc))
    for task in ENGINES:
        assert a["tasks"][task]["reasons"] == [str(refusal.value)]
    assert "sectors" not in a


# ---- crafted refusals ---------------------------------------------------------------------------------------
@needs_reader
@pytest.mark.parametrize(
    "doc, cluster",
    [
        (  # one spin-1 site among spin 1/2
            {
                "format": "spin_model/1",
                "N": 3,
                "S": [0.5, 1, 0.5],
                "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"exchange": 1.0, "sites": [1, 2]}],
            },
            None,
        ),
        ("xxz_chain", {"L": [64], "bc": "periodic"}),  # 64 sites
        ("xxz_chain", {"L": [2], "bc": "infinite"}),  # an infinite cluster
    ],
)
def test_refusals_give_the_reason_from_spin_model(doc, cluster):
    doc = sm.examples.document(doc) if isinstance(doc, str) else doc
    with pytest.raises(qed.errors.Unsupported) as refusal:
        qed.from_spin_model(doc, cluster)
    a = qed.support(doc, cluster=cluster)
    check_schema(a, sm.load(doc, cluster))
    for task in ENGINES:
        assert a["tasks"][task] == {"can": False, "engine": None, "cost": None, "reasons": [str(refusal.value)]}


@needs_reader
def test_a_memory_limit_refuses_with_the_numbers():
    doc = sm.examples.document("xxz_chain")
    free = qed.support(doc)
    tight = qed.support(doc, max_memory_gb=1e-3)
    check_schema(tight, sm.load(doc))
    largest = free["sectors"]["largest_block"]
    for task in ENGINES:
        t = tight["tasks"][task]
        assert not t["can"] and len(t["reasons"]) == 1
        assert "max_memory_gb = 0.001" in t["reasons"][0] and "GB" in t["reasons"][0]
        assert re.search(r"\d", t["reasons"][0]) and str(task) in t["reasons"][0]
        assert all(not v["can"] for v in t.get("engines", {}).values())
    assert f"{largest:,} states" in tight["tasks"]["ground_state"]["reasons"][0]
    # At a task's memory_gb its engine is kept, with the same cost; just below, that engine is refused
    # (the task takes a cheaper engine within the limit, or is refused).
    for task in ENGINES:
        t0 = free["tasks"][task]
        need = t0["cost"]["memory_gb"]
        at = qed.support(doc, max_memory_gb=need + 0.001)["tasks"][task]  # memory_gb is rounded to 0.001
        assert at["can"] and at["engine"] == t0["engine"] and at["cost"] == t0["cost"], (task, at)
        below = qed.support(doc, max_memory_gb=need - 0.002)["tasks"][task]
        assert below["engine"] != t0["engine"], (task, below)
        if below["can"]:
            assert below["cost"]["memory_gb"] <= need - 0.001 + 1e-9
        else:
            assert len(below["reasons"]) == 1 and "max_memory_gb" in below["reasons"][0]
    roomy = qed.support(doc, max_memory_gb=1e6)
    assert all(roomy["tasks"][t] == free["tasks"][t] for t in ENGINES)


@needs_reader
@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "8"])
def test_a_bad_memory_limit_is_refused(bad):
    with pytest.raises(qed.errors.InvalidRequest, match="max_memory_gb"):
        qed.support(sm.examples.document("xxz_chain"), max_memory_gb=bad)


@needs_reader
def test_a_file_the_reader_refuses_raises_as_from_spin_model():
    bad = {"format": "spin_model/1", "N": 2, "terms": [], "colour": 1}
    with pytest.raises(qed.errors.InvalidRequest) as refusal:
        qed.from_spin_model(bad)
    with pytest.raises(qed.errors.InvalidRequest) as answer:
        qed.support(bad)
    assert str(answer.value) == str(refusal.value)


# ---- the counted blocks are the engine's ----------------------------------------------------------------
@needs_reader
@pytest.mark.parametrize("name", SPIN_HALF)
def test_counted_blocks_are_the_engines(name):
    m = qed.from_spin_model(small(name))
    s = Sectors(m)
    assert sum(b.dim for b in s.blocks) == 2**m.n_sites  # every state in one block
    r = m.run(qed.eigs, per_block=1)  # every solved block, once
    assert sorted(b["dim"] for b in r.block_stats) == sorted(b.dim for b in s.solved), name
    assert s.summary()["largest_block"] == max(b["dim"] for b in r.block_stats)


@needs_reader
def test_counted_blocks_with_translations_flip_and_mirror():
    # A periodic chain: momenta (12), Sz with its mirror, the spin flip at Sz = 0 and K folding k with -k.
    m = qed.from_spin_model(sm.examples.document("xxz_chain"), cluster={"L": [12], "bc": "periodic"})
    s = Sectors(m)
    assert (s.sz, s.translations, s.spin_flip, s.time_reversal) == ("U1", 12, True, "K")
    assert sum(b.dim for b in s.blocks) == 2**12
    r = m.run(qed.eigs, per_block=1)
    assert sorted(b["dim"] for b in r.block_stats) == sorted(b.dim for b in s.solved)
    # A chain in a field along z: no flip, so no mirror; every Sz sector is solved.
    f = qed.from_spin_model(sm.examples.document("xxz_chain_field"), cluster={"L": [10], "bc": "periodic"})
    sf = Sectors(f)
    assert not sf.spin_flip and {b.n_up for b in sf.solved} == set(range(11))
    r = f.run(qed.eigs, per_block=1)
    assert sorted(b["dim"] for b in r.block_stats) == sorted(b.dim for b in sf.solved)


# ---- the command line, and the module ---------------------------------------------------------------------
def _env() -> dict:
    env = dict(os.environ)
    paths = [str(Path(qed.__file__).resolve().parents[1])]
    if sm is not None:
        paths.append(str(Path(sm.__file__).resolve().parents[1]))
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    return env


@needs_reader
def test_command_line_prints_the_answer(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps(sm.examples.document("tfim_chain")))
    run = subprocess.run(
        [sys.executable, "-m", "qed.support", str(path), "--max-memory-gb", "64"],
        capture_output=True,
        text=True,
        env=_env(),
        timeout=300,
    )
    assert run.returncode == 0, run.stderr
    assert "Warning" not in run.stderr
    assert json.loads(run.stdout) == qed.support(path, 64)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"format": "spin_model/1", "N": 2, "terms": [], "colour": 1}))
    run = subprocess.run(
        [sys.executable, "-m", "qed.support", str(bad)], capture_output=True, text=True, env=_env(), timeout=300
    )
    assert run.returncode == 2 and "refused by its reader" in run.stderr and run.stdout == ""


@needs_reader
def test_the_function_survives_importing_the_module():
    doc = sm.examples.document("xxz_chain")
    a = qed.support(doc)
    module = importlib.import_module("qed.support")  # binds qed.support to the command-line module
    assert qed.support(doc) == a and module(doc) == a and module.support(doc) == a
