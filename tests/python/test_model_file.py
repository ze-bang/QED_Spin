"""qed.from_spin_model: spin_model/1 model files against their reference reader.

The reader is the spin_model package. The tests that need it skip when it is not importable, or fail
if REQUIRE_SPIN_MODEL is set, as in CI; the builder and import tests run without it. Every spin-1/2
example of the reader's library must give the reader's matrix (to 1e-12) and ground energy (to 1e-9);
every other example must be refused.
"""

import json
import os
import sys

import numpy as np
import pytest

qed = pytest.importorskip("qed")

try:
    import spin_model as sm
except ImportError:
    if os.environ.get("REQUIRE_SPIN_MODEL"):
        raise
    sm = None

needs_reader = pytest.mark.skipif(sm is None, reason="the spin_model package (the reference reader) is not importable")

DENSE_MAX_SITES = 10  # the dense checks here; the cluster acceptance run goes to 12
MATRIX_TOL = 1e-12
ENERGY_TOL = 1e-9


def _examples(spin_half: bool) -> list:
    if sm is None:
        return []
    return [n for n in sm.examples.names() if (sm.examples.load(n).uniform_S == 0.5) == spin_half]


SPIN_HALF = _examples(True)
OTHER_SPINS = _examples(False)


def _clusters(dim: int) -> list:
    """Candidate finite clusters for a lattice of dimension ``dim``."""
    if dim == 1:
        return [{"L": [L], "bc": bc} for L in (12, 10, 8, 6, 4) for bc in ("periodic", "open")]
    if dim == 2:
        sizes = [(3, 3), (2, 3), (3, 2), (2, 2), (4, 1), (1, 4), (3, 1), (1, 3), (2, 1), (1, 2)]
        bcs = ["periodic", ["periodic", "open"], ["open", "periodic"], "open"]
        return [{"L": list(L), "bc": bc} for L in sizes for bc in bcs]
    sizes = [(3, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 1, 1)]
    bcs = ["periodic", ["periodic", "open", "open"], "open"]
    return [{"L": list(L), "bc": bc} for L in sizes for bc in bcs]


def small(name: str, nmax: int = DENSE_MAX_SITES):
    """The example on its default cluster when that has at most ``nmax`` sites, else on the candidate
    cluster with the most sites (then the most periodic directions) that the reader expands."""
    model = sm.examples.load(name)
    if model.N <= nmax:
        return model
    dim = len(sm.examples.document(name)["lattice"]["vectors"])
    best = None
    for cl in _clusters(dim):
        try:
            m = sm.examples.load(name, cl)
        except ValueError:  # the reader refuses the cluster (a bond onto one site, an alias)
            continue
        if not (2 <= m.N <= nmax) or not m.canonical()[0]:
            continue
        bc = cl["bc"] if isinstance(cl["bc"], list) else [cl["bc"]] * dim
        key = (m.N, sum(b == "periodic" for b in bc))
        if best is None or key > best[0]:
            best = (key, m)
    assert best is not None, f"{name}: no cluster of at most {nmax} sites expands"
    return best[1]


def qed_dense(H, n: int) -> np.ndarray:
    """H as QED_Spin applies it, column by column."""
    dim = 1 << n
    out = np.empty((dim, dim), complex)
    e = np.zeros(dim, complex)
    for j in range(dim):
        e[j] = 1.0
        out[:, j] = H.apply(e)
        e[j] = 0.0
    return out


def reader_dense(model) -> np.ndarray:
    """The reader's dense H (built from the terms as written, not from the canonical form), in QED_Spin's
    basis order. The reader's basis digit 0 is m = +1/2 and QED_Spin's set bit is spin up, so the reader's
    state code is the bitwise complement of QED_Spin's."""
    R = sm.ed.dense_hamiltonian(model)
    idx = (R.shape[0] - 1) ^ np.arange(R.shape[0])
    return R[np.ix_(idx, idx)]


# ---- HamiltonianBuilder.add_product (no reader needed) --------------------------------------------------
def test_add_product_equals_operator_product():
    b = qed.input.HamiltonianBuilder(4)
    b.add_product("+-z", [0, 1, 3], 0.5).add_product("z+", [2, 2], 0.25j).add_product("I", [2], 1.5)
    want = (
        qed.Operator.product(4, "+-z", [0, 1, 3], 0.5)
        + qed.Operator.product(4, "z+", [2, 2], 0.25j)
        + qed.Operator.product(4, "I", [2], 1.5)
    )
    assert len(b) == 3
    assert b.to_operator().equals(want)
    v = np.zeros(16, complex)
    v[4] = 1.0  # site 2 up, the rest down: S-_1 and S+_2 give zero, so only the constant acts
    assert np.allclose(b.to_operator().apply(v), 1.5 * v)


def test_add_product_refusals_leave_the_builder_unchanged():
    b = qed.input.HamiltonianBuilder(3)
    with pytest.raises(qed.errors.InvalidRequest, match="one letter of ops per site"):
        b.add_product("+-", [0])
    with pytest.raises(qed.errors.InvalidRequest, match="unknown operator letter"):
        b.add_product("+q", [0, 1])
    with pytest.raises(qed.errors.InvalidRequest, match="site index >= num_sites"):
        b.add_product("z", [3])
    with pytest.raises(TypeError):
        b.add_product(2, [0])
    with pytest.raises(TypeError):
        b.add_product("z", [-1])
    assert len(b) == 0


def test_without_the_reader_the_import_error_says_why(monkeypatch):
    monkeypatch.setitem(sys.modules, "spin_model", None)
    with pytest.raises(ImportError, match="spin_model package"):
        qed.from_spin_model({"format": "spin_model/1", "N": 2, "terms": []})


# ---- every spin-1/2 example against the reader ------------------------------------------------------------
@needs_reader
def test_the_library_has_spin_half_and_other_examples():
    assert len(SPIN_HALF) >= 10 and len(OTHER_SPINS) >= 1


@needs_reader
@pytest.mark.parametrize("name", SPIN_HALF)
def test_matrix_equals_the_reader(name):
    model = small(name)
    m = qed.from_spin_model(model)
    assert m.hash == model.hash and m.n_sites == model.N
    M = qed_dense(m.H, model.N)
    R = reader_dense(model)
    assert np.max(np.abs(M - R)) <= MATRIX_TOL, name


@needs_reader
@pytest.mark.parametrize("name", SPIN_HALF)
def test_spectrum_and_ground_energy_equal_the_reader(name):
    model = small(name)
    m = qed.from_spin_model(model)
    ref = np.linalg.eigvalsh(sm.ed.dense_hamiltonian(model))
    r = m.run(qed.eigs, 1)
    assert abs(r.energies[0] - ref[0]) <= ENERGY_TOL, name
    assert r.model["model_hash"] == model.hash
    # the symmetry hint splits H into sectors without changing a level
    full = np.sort(m.run(qed.spectrum).energies)
    assert np.max(np.abs(full - ref)) <= ENERGY_TOL, name


@needs_reader
@pytest.mark.parametrize("name", SPIN_HALF)
def test_ground_energy_on_the_default_cluster_equals_the_reference_ed(name):
    pytest.importorskip("scipy")  # the reader's sparse ED
    model = sm.examples.load(name)
    ref = sm.ed.ground_energy(model)["E0"]
    r = qed.from_spin_model(sm.examples.document(name)).run(qed.eigs, 1)
    assert abs(r.energies[0] - ref) <= ENERGY_TOL, name


@needs_reader
@pytest.mark.parametrize("name", OTHER_SPINS)
def test_other_spins_are_refused_with_the_reason(name):
    with pytest.raises(qed.errors.Unsupported, match="spin-1/2 models only"):
        qed.from_spin_model(sm.examples.document(name))


# ---- the file's features ---------------------------------------------------------------------------------------
@needs_reader
def test_explicit_form_with_constant_same_site_products_and_complex_terms(tmp_path):
    doc = {
        "format": "spin_model/1",
        "name": "three_spins",
        "energy_unit": "J",
        "N": 3,
        "S": 0.5,
        "terms": [
            {"c": 1.0, "ops": [["Sz", 0], ["Sz", 1]]},
            {"c": [0.3, 0.2], "ops": [["Sp", 0], ["Sm", 2]], "hc": True},
            {"c": [0.0, 0.7], "ops": [["Sz", 2], ["Sp", 2], ["Sz", 1]], "hc": True},
            {"exchange": [[0.2, 0.1, 0.0], [-0.1, 0.4, 0.3], [0.0, 0.3, -0.5]], "sites": [1, 2]},
            {"field": [0.1, -0.2, 0.3], "sites": [1]},
            {"chirality": 0.4, "sites": [0, 1, 2]},
        ],
        "constant": 1.25,
    }
    path = tmp_path / "three_spins.json"
    path.write_text(json.dumps(doc))
    model = sm.load(doc)
    for source in (doc, json.dumps(doc), path, str(path), model):
        m = qed.from_spin_model(source)
        assert m.hash == model.hash
    assert m.constant == 1.25 and m.name == "three_spins" and m.energy_unit == "J"
    assert np.max(np.abs(qed_dense(m.H, 3) - reader_dense(model))) <= MATRIX_TOL
    shifted = dict(doc, constant=0.0)
    e0 = qed.eigs(qed.from_spin_model(shifted).H, 1).energies[0]
    assert abs(qed.eigs(m.H, 1).energies[0] - (e0 + 1.25)) <= ENERGY_TOL


@needs_reader
def test_translation_hint_is_the_engine_translation():
    m = qed.from_spin_model(sm.examples.document("xxz_chain"), cluster={"L": [8], "bc": "periodic"})
    t = list(qed.symmetry.translation(8, 1))  # p[i] = i - 1: every spin moves one site on
    assert m.translations == {"T1": t}
    assert m.symmetry.spatial == [t]
    assert m.hints["U1:Sz"] and m.hints["translations"] == {"T1": True}
    open_chain = qed.from_spin_model(sm.examples.document("xxz_chain"), cluster={"L": [8], "bc": "open"})
    assert open_chain.translations == {} and open_chain.symmetry.spatial is None


@needs_reader
def test_a_translation_that_breaks_h_is_not_hinted():
    model = sm.load(sm.examples.document("xxz_chain"), cluster={"L": [6], "bc": "periodic"})
    explicit = model.to_dict()  # the explicit form; its geometry still lists the translation T1
    explicit["terms"].append({"field": [0.0, 0.0, 0.3], "sites": [0]})  # a field on site 0 alone breaks T1
    m = qed.from_spin_model(explicit)
    assert m.hints["translations"] == {"T1": False}
    assert m.translations == {} and m.symmetry.spatial is None
    ref = np.linalg.eigvalsh(sm.ed.dense_hamiltonian(sm.load(explicit)))[0]
    assert abs(m.run(qed.eigs, 1).energies[0] - ref) <= ENERGY_TOL


@needs_reader
def test_provenance_and_record():
    m = qed.from_spin_model(sm.examples.document("tfim_chain"), cluster={"L": [6], "bc": "periodic"})
    p = m.provenance
    assert p["model_hash"] == m.hash and p["format"] == "spin_model/1" and p["n_sites"] == 6
    assert p["spin_model_version"] == sm.__version__ and p["qed_version"] == qed.__version__
    r = m.run(qed.thermal, [1.0], method="exact")
    assert r.model == p and r.model is not p
    assert m.record(qed.eigs(m.H, 1)).model["model_hash"] == m.hash
    with pytest.raises(qed.errors.InvalidRequest, match="cannot attach"):
        m.record(1.0)
    assert "tfim_chain" in repr(m)


@needs_reader
def test_refusals_name_the_reason():
    doc = sm.examples.document("xxz_chain")
    with pytest.raises(qed.errors.Unsupported, match="infinite"):
        qed.from_spin_model(doc, cluster={"L": [2], "bc": "infinite"})
    with pytest.raises(qed.errors.Unsupported, match="fewer than 64"):
        qed.from_spin_model(doc, cluster={"L": [64], "bc": "periodic"})
    not_hermitian = {"format": "spin_model/1", "N": 2, "terms": [{"c": 1.0, "ops": [["Sp", 0], ["Sm", 1]]}]}
    with pytest.raises(qed.errors.InvalidRequest, match="Hermitian"):
        qed.from_spin_model(not_hermitian)
    with pytest.raises(qed.errors.InvalidRequest, match="unknown"):
        qed.from_spin_model({"format": "spin_model/1", "N": 2, "terms": [], "colour": 1})
    with pytest.raises(qed.errors.InvalidRequest, match="'cluster' applies"):
        qed.from_spin_model(sm.load(doc), cluster={"L": [4], "bc": "periodic"})
