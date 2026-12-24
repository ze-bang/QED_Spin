"""golden.py retire: a case of a feature that is gone leaves its name in the reference, not its values."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("qed")
import golden
import cases

ENTRY = {"sha", "date", "cases", "reason"}


def test_a_retired_case_leaves_its_name_only(monkeypatch, tmp_path):
    record = {"values": {"energies": [-0.75, 0.25]}, "tier": "exact", "seconds": 0.1}
    doc = {"meta": {}, "records": {"gone": record, "kept": record}, "quarantine": {"gone": ["a difference"]}}
    ref = tmp_path / "ref.json.gz"
    with gzip.open(ref, "wt") as f:
        json.dump(doc, f)
    monkeypatch.setattr(cases, "build_cases", lambda device: [])
    argv = ["golden.py", "retire", "--ref", str(ref), "--only", "gone", "--reason", "removed on purpose"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as end:
        golden.main()
    assert end.value.code == 0

    doc = golden._load(ref)
    assert (doc["records"], doc["quarantine"]) == ({"kept": record}, {})
    (entry,) = doc["meta"]["retired"]
    assert set(entry) == ENTRY, sorted(entry)
    assert (entry["cases"], entry["reason"]) == (["gone"], "removed on purpose")


@pytest.mark.parametrize("ref", sorted(Path(__file__).parent.rglob("*.json.gz")), ids=lambda ref: ref.name)
def test_a_stored_reference_holds_no_retired_values(ref):
    for entry in golden._load(ref)["meta"].get("retired", []):
        assert set(entry) == ENTRY, f"{entry['reason']}: {sorted(entry)}"
