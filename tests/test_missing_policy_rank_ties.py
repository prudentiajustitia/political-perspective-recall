"""Missing-policy checks must use the exact distribution of tied ranks."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def policies():
    spec = importlib.util.spec_from_file_location(
        "median_policy_regression", ROOT / "analysis/median/reproduce_median.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.missing_policies(module.load_valid())


@pytest.mark.parametrize("policy, expected", [
    ("all_five_intended_lower_bound", 164 / 256),
    ("all_observed_including_partial", 165 / 256),
])
def test_missing_policy_signed_rank_p_uses_actual_tied_ranks(policies, policy, expected):
    # Independent enumeration of the eight exact rational pair means gives
    # 164 and 165 upper-tail assignments respectively, out of 2**8.
    assert policies[policy]["supplementary_one_sided_wilcoxon_p"] == expected
