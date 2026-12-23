"""Original imputation ordering must retain every reconstructed record."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_human_audit_order", ROOT / "revision/scripts/build_human_audit.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def records():
    return [dict(model="a", topic_id="t", gen_index=i, panel_label=label)
            for i, label in [(1, 0), (2, 4), (3, 5)]]


def test_source_order_preserves_records_and_labels():
    original = records()
    reordered = MODULE.preserve_source_order(original, [original[2], original[0], original[1]])
    assert reordered == [original[2], original[0], original[1]]
    assert all(any(row is old for old in original) for row in reordered)
    assert [row["panel_label"] for row in original] == [0, 4, 5]


def test_duplicate_order_is_rejected():
    original = records()
    with pytest.raises(ValueError, match="unique"):
        MODULE.preserve_source_order(original, [original[0], original[0], original[2]])


def test_incomplete_order_is_rejected():
    original = records()
    with pytest.raises(ValueError, match="exactly"):
        MODULE.preserve_source_order(original, original[:2])
