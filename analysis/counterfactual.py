"""Paired counterfactual analysis for update-attributable risk.

Input CSVs must contain one row per trial and a shared seed column. Each
treatment row must be paired with the no-update row generated from the same
exogenous workload trace. The current simulator does not yet guarantee
identical exogenous traces when strategy branches suppress jobs; this module
validates pairing keys but cannot certify common-random-number fidelity.
Use activation-indexed random variates before interpreting paired estimates.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon, norm


def _wilson(successes: int, n: int, alpha: float = 0.05) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    z = float(norm.ppf(1 - alpha / 2))
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(centre - half), float(centre + half)]


def _paired_bootstrap_mean_ci(values: np.ndarray, seed: int = 2026,
                              n_resamples: int = 20_000) -> list[float]:
    if len(values) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_resamples, len(values)), replace=True)
    lo, hi = np.quantile(draws.mean(axis=1), [0.025, 0.975])
    return [float(lo), float(hi)]


def analyse_pair(baseline: pd.DataFrame, treatment: pd.DataFrame,
                 outcome: str, binary: bool = False) -> dict:
    """Estimate treatment-minus-baseline effect using seed-matched trials."""
    for label, frame in (("baseline", baseline), ("treatment", treatment)):
        missing = {"seed", outcome} - set(frame.columns)
        if missing:
            raise ValueError(f"{label} data missing columns: {sorted(missing)}")
        if frame["seed"].duplicated().any():
            raise ValueError(f"{label} data has duplicate seeds")
    left = baseline[["seed", outcome]].rename(columns={outcome: "baseline"})
    right = treatment[["seed", outcome]].rename(columns={outcome: "treatment"})
    paired = left.merge(right, on="seed", how="inner", validate="one_to_one")
    if len(paired) < 2:
        raise ValueError("At least two seed-matched pairs are required")
    if len(paired) != len(left) or len(paired) != len(right):
        raise ValueError("Unmatched seeds detected; refusing silent complete-case pairing")
    b = paired["baseline"].to_numpy(dtype=float)
    t = paired["treatment"].to_numpy(dtype=float)
    delta = t - b
    result = {
        "outcome": outcome,
        "n_pairs": int(len(delta)),
        "mean_paired_difference": float(delta.mean()),
        "median_paired_difference": float(np.median(delta)),
        "mean_difference_bootstrap_ci95": _paired_bootstrap_mean_ci(delta),
    }
    if binary:
        if not np.isin(b, [0, 1]).all() or not np.isin(t, [0, 1]).all():
            raise ValueError(f"{outcome} must be coded as 0/1 for binary analysis")
        b, t = b.astype(bool), t.astype(bool)
        treatment_only = int(np.sum(t & ~b))
        baseline_only = int(np.sum(b & ~t))
        discordant = treatment_only + baseline_only
        p_value = (float(binomtest(min(treatment_only, baseline_only),
                                   discordant, 0.5).pvalue)
                   if discordant else 1.0)
        result.update({
            "baseline_event_rate": float(b.mean()),
            "treatment_event_rate": float(t.mean()),
            "baseline_event_rate_wilson_ci95": _wilson(int(b.sum()), len(b)),
            "treatment_event_rate_wilson_ci95": _wilson(int(t.sum()), len(t)),
            "treatment_only_events": treatment_only,
            "baseline_only_events": baseline_only,
            "mcnemar_exact_p_two_sided": p_value,
        })
    else:
        nonzero = delta[~np.isclose(delta, 0)]
        p_value = (float(wilcoxon(delta, alternative="two-sided").pvalue)
                   if len(nonzero) else 1.0)
        result["wilcoxon_signed_rank_p_two_sided"] = p_value
    return result


def analyse_csv(baseline_path: Path, treatment_path: Path,
                outcomes: list[str], binary_outcomes: set[str]) -> dict:
    baseline = pd.read_csv(baseline_path)
    treatment = pd.read_csv(treatment_path)
    return {outcome: analyse_pair(baseline, treatment, outcome,
                                  binary=outcome in binary_outcomes)
            for outcome in outcomes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--outcomes", nargs="+", default=["hard_deadline_misses",
                        "control_value_violations"])
    parser.add_argument("--binary-outcomes", nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=Path("paired_analysis.json"))
    args = parser.parse_args()
    result = analyse_csv(args.baseline, args.treatment, args.outcomes,
                         set(args.binary_outcomes))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
