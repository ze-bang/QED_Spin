"""The rule that decides whether a grid cell fails the run (expected.py), on a small table and wired
into test_cell. Runs with the default selection: no cell is computed."""

import pytest

from . import test_grid
from .expected import EXPECTED, Listed, verdict

TABLE = (
    Listed("eigs-lg-a-cpu", "wrong", "reason one"),
    Listed("eigs-lg-b-cpu", "crash", "reason two"),
    Listed("dynT_zz-lg-c-gpu", "wrong", "reason three", rounding=True),
    Listed("eigs-lg-d-cpu", "wrong", "first entry"),
    Listed("eigs-lg-d-cpu", "wrong", "second entry"),
)


@pytest.mark.parametrize(
    "cell,status,complaint",
    [
        ("eigs-lg-x-cpu", "pass", ""),
        ("eigs-lg-x-cpu", "wrong", "ended as wrong: a cell not listed in expected.py must pass"),
        ("eigs-lg-x-cpu", "refused", "ended as refused: a cell not listed"),
        ("eigs-lg-x-cpu", "missing", "ended as missing: a cell not listed"),
        ("eigs-lg-x-cpu", "crash", "ended as crash: a cell not listed"),
        ("eigs-lg-a-cpu", "wrong", ""),
        ("eigs-lg-a-cpu", "pass", "passes, but expected.py lists it as wrong (reason one): delete its entry"),
        ("eigs-lg-a-cpu", "crash", "ended as crash, but expected.py lists it as wrong (reason one)"),
        ("eigs-lg-b-cpu", "crash", ""),
        ("eigs-lg-b-cpu", "wrong", "ended as wrong, but expected.py lists it as crash (reason two)"),
        ("dynT_zz-lg-c-gpu", "wrong", ""),
        ("dynT_zz-lg-c-gpu", "pass", ""),
        ("dynT_zz-lg-c-gpu", "crash", "ended as crash, but expected.py lists it as wrong (reason three)"),
        ("eigs-lg-d-cpu", "wrong", "is listed 2 times"),
        ("eigs-lg-d-cpu", "pass", "is listed 2 times"),
    ],
)
def test_verdict(cell, status, complaint):
    said = verdict(cell, status, TABLE)
    assert said.startswith(f"{cell} {complaint}") if complaint else said == ""


def test_the_table_lists_cells_of_the_grid():
    cells = {p.id for p in test_grid._cells()}
    for r in EXPECTED:
        assert r.cell in cells, f"{r.cell} is no cell of the grid: delete its entry in expected.py"
        assert r.status in ("wrong", "refused", "missing", "crash") and r.why, r
        assert verdict(r.cell, r.status, EXPECTED) == ""


def test_a_crash_fails_every_cell(monkeypatch):
    def crash(*args):
        raise RuntimeError("planted crash")

    monkeypatch.setattr(test_grid, "_run", crash)
    monkeypatch.setattr(test_grid, "_gpu_available", lambda: True)
    monkeypatch.setattr(test_grid, "REPORT", [])
    survived = []
    for p in test_grid._cells():
        try:
            test_grid.test_cell(*p.values, monkeypatch)
        except AssertionError as e:
            assert f"{p.id} ended as crash" in str(e) and "planted crash" in str(e)
        else:
            survived.append(p.id)
    assert survived == [r.cell for r in EXPECTED if r.status == "crash"]
