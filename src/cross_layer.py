"""
Cross-layer comparison module (guide §5).

Computes divergence metrics between simulation (AggregateResult) and
execution layer (aggregate dict from execution/analysis.py) for each
strategy-workload pair, then produces a per-experiment fidelity score.

Metric mapping (guide §5.1)
---------------------------
  Simulation metric          Execution metric
  ─────────────────────────  ────────────────────────────
  hard_deadline_misses rate  timeout_rate
  update_aborted_rate        aborted_rate
  latency_ms                 update_latency_mean_ms
  preemption_count (mean)    context_switches_mean
  unavailability_ms          downtime_mean_ms

Note: cpu_utilisation was removed from the metric map.  The simulation
tracks theoretical worst-case utilisation (fraction 0–1 from RTA/task
periods) while the execution layer records OS-level process CPU% via
psutil — incompatible scales and semantics.  update_aborted_rate
replaces it because both layers measure the same event (fraction of
update attempts that had to be aborted) with directly comparable values.

Divergence formula (guide §5.2)
--------------------------------
  deviation = abs(sim_val - exec_val) / max(abs(sim_val), 1e-9)
  Clamped to [0, 1] before averaging.
  fidelity = 1 - mean(all clamped deviations)

Output (guide §5.3)
-------------------
  cross_layer_comparison.json — sim results, exec results, deviations,
                                 fidelity score.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from models import AggregateResult


# ---------------------------------------------------------------------------
# Metric mapping
# ---------------------------------------------------------------------------

# Each entry: (sim_field, exec_field, alignment note)
METRIC_MAP: list[tuple[str, str, str]] = [
    ("miss_rate_mean",       "timeout_rate",           "deadline misses ↔ timeouts"),
    ("update_aborted_rate",  "aborted_rate",           "update abort rate agreement"),
    ("latency_mean",         "update_latency_mean_ms", "same semantic meaning"),
    ("preemption_count",     "context_switches_mean",  "approximate correspondence"),
    ("unavail_mean",         "downtime_mean_ms",       "direct comparison"),
]

# preemption_count is not stored on AggregateResult (it comes from raw
# SimResult averages).  The orchestrator passes it in via sim_extra.
# All other fields in the map are direct AggregateResult attributes.


def _sim_value(agg: AggregateResult, sim_field: str, sim_extra: dict) -> float:
    """Extract a simulation metric value from AggregateResult or sim_extra."""
    # Fields directly on AggregateResult
    direct_map = {
        "miss_rate_mean":      agg.miss_rate_mean,
        "update_aborted_rate": agg.update_aborted_rate,
        "latency_mean":        agg.latency_mean,
        "unavail_mean":        agg.unavail_mean,
    }
    if sim_field in direct_map:
        return float(direct_map[sim_field])
    # Fields that require raw SimResult averages — passed in via sim_extra
    return float(sim_extra.get(sim_field, 0.0))


# ---------------------------------------------------------------------------
# Divergence computation
# ---------------------------------------------------------------------------

def compute_divergence(
    agg: AggregateResult,
    exec_agg: dict,
    sim_extra: dict | None = None,
) -> dict:
    """Compute per-metric divergence between simulation and execution.

    Parameters
    ----------
    agg       : AggregateResult from simulation.
    exec_agg  : aggregate dict from execution/analysis.py.
    sim_extra : optional dict with additional sim metrics
                {'cpu_utilisation': float, 'preemption_count': float}.

    Returns a dict with keys:
      'metrics'  — list of per-metric deviation records
      'fidelity' — overall fidelity score in [0, 1]
      'schedulability_error' — bool (RTA predicted safe != exec observed safe)
    """
    sim_extra = sim_extra or {}
    deviations: list[dict] = []

    for sim_field, exec_field, note in METRIC_MAP:
        sim_val  = _sim_value(agg, sim_field, sim_extra)
        exec_val = float(exec_agg.get(exec_field, 0.0))

        # Normalised absolute deviation, clamped to [0, 1]
        denom = max(abs(sim_val), 1e-9)
        raw_dev = abs(sim_val - exec_val) / denom
        clamped = min(1.0, raw_dev)

        deviations.append({
            "sim_field":   sim_field,
            "exec_field":  exec_field,
            "sim_value":   round(sim_val,  6),
            "exec_value":  round(exec_val, 6),
            "deviation":   round(raw_dev,  6),
            "clamped":     round(clamped,  6),
            "note":        note,
        })

    fidelity = fidelity_score([d["clamped"] for d in deviations])

    # Schedulability error: RTA predicted safe ↔ execution observed safe
    exec_observed_safe = not exec_agg.get("aborted_rate", 0.0) > 0.5
    schedulability_error = (not agg.rta_predicted_unsafe) != exec_observed_safe

    return {
        "metrics":               deviations,
        "fidelity":              round(fidelity, 4),
        "schedulability_error":  schedulability_error,
    }


def fidelity_score(clamped_deviations: list[float]) -> float:
    """1 - mean(clamped deviations); 1.0 = perfect agreement."""
    if not clamped_deviations:
        return 1.0
    return max(0.0, 1.0 - sum(clamped_deviations) / len(clamped_deviations))


# ---------------------------------------------------------------------------
# Latency / utilisation deviation helpers (guide §5.2)
# ---------------------------------------------------------------------------

def latency_deviation(sim_mean: float, exec_mean: float) -> float:
    """Normalised absolute latency deviation."""
    return abs(sim_mean - exec_mean) / max(abs(sim_mean), 1e-9)


def utilization_deviation(sim_util: float, exec_util: float) -> float:
    """Normalised absolute utilization deviation."""
    return abs(sim_util - exec_util) / max(abs(sim_util), 1e-9)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_cross_layer_json(
    path: Path,
    agg: AggregateResult,
    exec_agg: dict,
    divergence: dict,
) -> None:
    """Write simulation + execution results + deviations side-by-side to JSON."""
    sim_summary = {
        "experiment_id":      agg.experiment_id,
        "strategy":           agg.strategy,
        "load":               agg.load,
        "n_trials":           agg.n_trials,
        "latency_mean_ms":    round(agg.latency_mean,      4),
        "unavail_mean_ms":    round(agg.unavail_mean,       4),
        "miss_rate_mean":     round(agg.miss_rate_mean,     6),
        "css_score":          round(agg.css_score,          4),
        "rta_predicted_unsafe": agg.rta_predicted_unsafe,
        "sim_observed_unsafe":  agg.sim_observed_unsafe,
    }

    output = {
        "simulation":  sim_summary,
        "execution":   exec_agg,
        "divergence":  divergence,
    }
    path.write_text(json.dumps(output, indent=2))
