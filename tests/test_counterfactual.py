import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from counterfactual import analyse_pair


def test_continuous_pairing_reports_paired_effect():
    baseline = pd.DataFrame({"seed": [1, 2, 3], "misses": [0, 1, 2]})
    treatment = pd.DataFrame({"seed": [1, 2, 3], "misses": [1, 1, 3]})
    result = analyse_pair(baseline, treatment, "misses")
    assert result["n_pairs"] == 3
    assert result["mean_paired_difference"] == pytest.approx(2 / 3)
    assert "wilcoxon_signed_rank_p_two_sided" in result


def test_binary_pairing_uses_exact_mcnemar():
    baseline = pd.DataFrame({"seed": [1, 2, 3, 4], "breach": [0, 0, 1, 0]})
    treatment = pd.DataFrame({"seed": [1, 2, 3, 4], "breach": [1, 0, 1, 1]})
    result = analyse_pair(baseline, treatment, "breach", binary=True)
    assert result["treatment_only_events"] == 2
    assert result["baseline_only_events"] == 0
    assert 0 <= result["mcnemar_exact_p_two_sided"] <= 1


def test_unmatched_seeds_are_rejected():
    baseline = pd.DataFrame({"seed": [1, 2], "misses": [0, 1]})
    treatment = pd.DataFrame({"seed": [1, 3], "misses": [0, 1]})
    with pytest.raises(ValueError, match="Unmatched seeds"):
        analyse_pair(baseline, treatment, "misses")


def test_duplicate_seeds_are_rejected():
    baseline = pd.DataFrame({"seed": [1, 1], "misses": [0, 1]})
    treatment = pd.DataFrame({"seed": [1, 2], "misses": [0, 1]})
    with pytest.raises(ValueError, match="duplicate seeds"):
        analyse_pair(baseline, treatment, "misses")
