"""Paired counterfactual analysis for update-attributable DSU risk."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Sequence
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binom, truncnorm

PAIR_KEYS = ("seed", "load", "utilisation", "drift_rate", "trigger_time_ms")

@dataclass(frozen=True)
class PairedEffect:
    strategy: str
    n_pairs: int
    mean_delta_hard_loss: float
    median_delta_hard_loss: float
    hard_loss_ci95: tuple[float, float]
    wilcoxon_p: float
    baseline_breach_rate: float
    update_breach_rate: float
    breach_risk_difference: float
    breach_risk_difference_ci95: tuple[float, float]
    mcnemar_p: float
    abort_rate: float
    def to_dict(self):
        return asdict(self)

def _bootstrap_mean_ci(x, seed=2026, n_resamples=10000):
    x = np.asarray(x, dtype=float)
    if not len(x): return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sims = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n_resamples)])
    return tuple(float(v) for v in np.quantile(sims, [.025, .975]))

def _mcnemar_exact(a, b):
    discordant_01 = int(np.sum((a == 0) & (b == 1)))
    discordant_10 = int(np.sum((a == 1) & (b == 0)))
    n = discordant_01 + discordant_10
    return 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(discordant_01, discordant_10), n, .5)))

def holm_adjust(p_values: Sequence[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p_values must be a one-dimensional sequence in [0, 1]")
    if not len(p): return []
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    out = np.empty(len(p)); out[order] = adj
    return out.tolist()

def analyse_counterfactual(trials: pd.DataFrame, *, baseline_strategy="none",
                           pair_keys=PAIR_KEYS, strategies=None,
                           n_resamples=10000, seed=2026) -> list[PairedEffect]:
    required = {"strategy", "hard_deadline_misses", "dropped_hard_jobs",
                "control_value_violations", "update_aborted", *pair_keys}
    missing = sorted(required - set(trials.columns))
    if missing: raise ValueError(f"trial data missing required columns: {missing}")
    if trials.duplicated([*pair_keys, "strategy"]).any():
        raise ValueError("duplicate trial rows for the same pair keys and strategy")
    d = trials.copy()
    for col in ("hard_deadline_misses", "dropped_hard_jobs", "control_value_violations"):
        d[col] = pd.to_numeric(d[col], errors="raise")
        if (d[col] < 0).any(): raise ValueError(f"{col} must be non-negative")
    d["hard_loss"] = d.hard_deadline_misses + d.dropped_hard_jobs
    d["plant_breach"] = d.control_value_violations > 0
    d["update_aborted"] = d.update_aborted.astype(bool)
    base = d[d.strategy == baseline_strategy]
    if base.empty: raise ValueError(f"baseline strategy {baseline_strategy!r} not found")
    candidates = list(strategies) if strategies is not None else sorted(set(d.strategy)-{baseline_strategy})
    results = []
    for strategy in candidates:
        t = d[d.strategy == strategy]
        m = base[[*pair_keys, "hard_loss", "plant_breach"]].merge(
            t[[*pair_keys, "hard_loss", "plant_breach", "update_aborted"]],
            on=list(pair_keys), how="inner", suffixes=("_baseline", "_treated"),
            validate="one_to_one")
        if len(m) != len(base) or len(m) != len(t):
            raise ValueError(f"unmatched rows for {strategy!r}: baseline={len(base)}, treated={len(t)}, pairs={len(m)}")
        delta = (m.hard_loss_treated-m.hard_loss_baseline).to_numpy(float)
        b0, b1 = m.plant_breach_baseline.to_numpy(bool), m.plant_breach_treated.to_numpy(bool)
        try: p_w = float(wilcoxon(delta).pvalue)
        except ValueError: p_w = 1.0
        rd = float(np.mean(b1.astype(float)-b0.astype(float)))
        results.append(PairedEffect(strategy, len(m), float(delta.mean()), float(np.median(delta)),
            _bootstrap_mean_ci(delta, seed, n_resamples), p_w, float(b0.mean()), float(b1.mean()),
            rd, _bootstrap_mean_ci(b1.astype(float)-b0.astype(float), seed+1, n_resamples),
            _mcnemar_exact(b0, b1), float(m.update_aborted.mean())))
    return results

def activation_draws(seed, task_index, activation_index, jitter_max_ms, bcet_ms, wcet_ms):
    """Activation-indexed exogenous draws; treatment skips cannot shift later draws."""
    if min(seed, task_index, activation_index) < 0 or jitter_max_ms < 0 or bcet_ms < 0 or wcet_ms < bcet_ms:
        raise ValueError("invalid seed, index, jitter, or execution-time bounds")
    jr = np.random.default_rng(np.random.SeedSequence([seed, task_index, activation_index, 0x4A17]))
    cr = np.random.default_rng(np.random.SeedSequence([seed, task_index, activation_index, 0xC0DE]))
    jitter = float(jr.uniform(0, jitter_max_ms)) if jitter_max_ms else 0.0
    if wcet_ms == bcet_ms: wcet = float(bcet_ms)
    else:
        mean, sigma = (bcet_ms+wcet_ms)/2, (wcet_ms-bcet_ms)/4
        wcet = float(truncnorm.ppf(np.clip(cr.uniform(), 1e-9, 1-1e-9),
                                   (bcet_ms-mean)/sigma, (wcet_ms-mean)/sigma,
                                   loc=mean, scale=sigma))
    return jitter, wcet

def write_analysis(trials_csv, output_json, **kwargs):
    effects = analyse_counterfactual(pd.read_csv(trials_csv), **kwargs)
    Path = __import__("pathlib").Path
    Path(output_json).write_text(json.dumps([e.to_dict() for e in effects], indent=2), encoding="utf-8")
    return effects
