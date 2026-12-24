"""The grid cells that do not pass, and what a cell's status means for the run (verdict)."""

from __future__ import annotations

from typing import NamedTuple


class Listed(NamedTuple):
    """A cell known not to pass: its id (task-content-model-backend), the status it must give and
    why. ``rounding``: the status turns on rounding errors, so the cell may also pass."""

    cell: str
    status: str
    why: str
    rounding: bool = False


# Only a cell whose cause is understood is listed; a new failure is a finding first.
EXPECTED: tuple = ()


def verdict(cell, status, table):
    """What is wrong with ``cell`` ending as ``status``, or "" when ``table`` asks for just that: a
    cell that is not listed must pass, a listed one must give its listed status."""
    rows = [r for r in table if r.cell == cell]
    if len(rows) > 1:
        return f"{cell} is listed {len(rows)} times in expected.py: keep one entry"
    if not rows:
        return "" if status == "pass" else f"{cell} ended as {status}: a cell not listed in expected.py must pass"
    listed = rows[0]
    if status == listed.status or (status == "pass" and listed.rounding):
        return ""
    if status == "pass":
        return f"{cell} passes, but expected.py lists it as {listed.status} ({listed.why}): delete its entry"
    return f"{cell} ended as {status}, but expected.py lists it as {listed.status} ({listed.why})"
