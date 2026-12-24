"""The golden references are public: neither a stored file nor a new one of golden.py holds a path of a machine."""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

qed = pytest.importorskip("qed")
import golden
import cases

ROOT = Path(__file__).resolve().parents[3]


def test_no_tracked_gz_file_holds_a_path():
    """All .gz files of the repository, because a search of its text does not look inside them."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout: nothing is published from here")
    listed = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z", "*.gz"], check=True, capture_output=True, text=True
    )
    files = {name: gzip.decompress((ROOT / name).read_bytes()) for name in listed.stdout.split("\0") if name}
    assert files, "git lists no .gz file: the golden references are missing"
    paths = {name: set(re.findall(rb"/(?:project|scratch|home)/[^\s\"]*", text)) for name, text in files.items()}
    assert not any(paths.values()), f"store <path> instead of these: {paths}"


def test_a_new_reference_holds_no_path(monkeypatch, tmp_path):
    toy = cases.GCase("toy", "exact", lambda: {"energies": [-0.75, 0.25]})
    monkeypatch.setattr(cases, "build_cases", lambda device: [toy])
    monkeypatch.setattr(cases, "dense_spectra", dict)
    monkeypatch.setenv("QED_CORE_DIR", str(tmp_path))  # one that the engine's registry knows,
    monkeypatch.setenv("QED_PYBIND11_DIR", "~/pybind11")  # and one that it does not, with no "/" in front
    monkeypatch.setenv("ED_SYM_REAL", "1")
    monkeypatch.setattr(sys, "argv", ["golden.py", "record", "--out", str(tmp_path / "new.json.gz")])
    with pytest.raises(SystemExit) as end:
        golden.main()
    assert end.value.code == 0

    text = gzip.decompress((tmp_path / "new.json.gz").read_bytes()).decode()
    meta = json.loads(text)["meta"]
    env, package, extension = meta["env"], Path(qed.__file__).parent, Path(qed._core.__file__)
    assert [env["QED_CORE_DIR"], env["_registered"]["QED_CORE_DIR"], env["QED_PYBIND11_DIR"]] == ["<path>"] * 3
    assert env["ED_SYM_REAL"] == env["_registered"]["ED_SYM_REAL"] == "1"
    assert meta["qed_file"] == f"{package.name} [core: {extension.name}]"
    assert "/" not in json.dumps([env, meta["qed_file"]])
    assert not [folder for folder in (tmp_path, ROOT, package, extension.parent) if str(folder) in text]
