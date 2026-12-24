"""The tolerance classes of golden.py are those that the cases use."""

import pytest

pytest.importorskip("qed")
import golden
import cases


def test_every_tolerance_class_has_a_case():
    assert set(golden.TOL) == {case.tier for case in cases.build_cases()}
