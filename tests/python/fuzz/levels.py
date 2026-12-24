"""Helpers of fuzz.py: the multiplet check, and the note for a step the fuzzer goes on without."""

import sys


def skipped(what, e):
    """One line on stderr for a step the fuzzer goes on without."""
    print(f"fuzz: {what} skipped: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def multiplet_deficit(r, upto):
    """Levels among the first that cover `upto` states whose full-basis multiplet() returns
    fewer vectors than the level's multiplicity: [(level, got, multiplicity)]."""
    out, n = [], 0
    for i, L in enumerate(r.levels):
        if n >= upto:
            break
        n += int(L.multiplicity)
        if L.vector < 0:
            continue
        try:
            got = len(r._raw.multiplet(r._spec, i, -1, 0))
        except Exception as e:  # noqa: BLE001
            skipped(f"multiplet of level {i}", e)
            continue
        if got < int(L.multiplicity):
            out.append([i, got, int(L.multiplicity)])
    return out
