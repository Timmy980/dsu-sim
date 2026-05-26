"""
Execution layer — Result aggregation.

Mirrors the structure of src/analysis.py but operates on ExecutionResult
objects instead of SimResult objects.

Public functions
----------------
aggregate_execution_trials(results) -> dict
    Compute mean, std, 95% CI for all key metrics across trials.

execution_observed_safe(results) -> bool
    Returns True when no trial produced timeouts or excessive errors.

save_execution_aggregate(aggregate, path)
    Write the aggregate dict to JSON.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models import ExecutionResult


# ---------------------------------------------------------------------------
# Statistics helpers (mirrors src/analysis.py)
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _ci95(vals: list[float]) -> tuple[float, float]:
    n = len(vals)
    if n <= 1:
        m = _mean(vals)
        return (m, m)
    m = _mean(vals)
    hw = 1.96 * _std(vals) / math.sqrt(n)
    return (m - hw, m + hw)


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sorted_vals = sorted(vals)
    idx = int(p / 100 * len(sorted_vals))
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def aggregate_execution_trials(results: list[ExecutionResult]) -> dict:
    """Compute per-config statistics from a list of trial ExecutionResults.

    Structure mirrors AggregateResult but is returned as a plain dict to
    avoid adding a new dataclass for something that is only serialised to
    JSON and passed to cross_layer.py.
    """
    if not results:
        return _empty_aggregate()

    latencies   = [r.update_latency_ms        for r in results]
    downtimes   = [r.downtime_ms              for r in results]
    recoveries  = [r.recovery_time_ms         for r in results]
    cpu_utils   = [r.cpu_utilization_mean     for r in results]
    mem_mbs     = [r.memory_usage_mean_mb     for r in results]
    resp_lats   = [r.response_latency_mean_ms for r in results]
    resp_p95s   = [r.response_latency_p95_ms  for r in results]
    throughputs = [r.throughput_mean          for r in results]
    ctx_sw      = [float(r.context_switches)  for r in results]

    aborted_rate  = sum(1 for r in results if r.update_aborted) / len(results)
    timeout_rate  = sum(r.timeout_count  for r in results) / max(len(results), 1)
    error_rate    = sum(r.error_count    for r in results) / max(len(results), 1)
    drop_rate     = sum(r.dropped_requests for r in results) / max(len(results), 1)

    first = results[0]

    return {
        "experiment_id":             first.experiment_id,
        "strategy":                  first.strategy,
        "workload":                  first.workload,
        "n_trials":                  len(results),

        "update_latency_mean_ms":    _mean(latencies),
        "update_latency_std_ms":     _std(latencies),
        "update_latency_ci95":       _ci95(latencies),
        "update_latency_p95_ms":     _percentile(latencies, 95),

        "downtime_mean_ms":          _mean(downtimes),
        "downtime_std_ms":           _std(downtimes),
        "downtime_ci95":             _ci95(downtimes),

        "recovery_time_mean_ms":     _mean(recoveries),

        "cpu_utilization_mean":      _mean(cpu_utils),
        "memory_usage_mean_mb":      _mean(mem_mbs),

        "response_latency_mean_ms":  _mean(resp_lats),
        "response_latency_p95_ms":   _mean(resp_p95s),

        "throughput_mean":           _mean(throughputs),
        "throughput_degradation":    _throughput_degradation(results),

        "context_switches_mean":     _mean(ctx_sw),

        "aborted_rate":              aborted_rate,
        "timeout_rate":              timeout_rate,
        "error_rate":                error_rate,
        "drop_rate":                 drop_rate,
    }


def _throughput_degradation(results: list[ExecutionResult]) -> float:
    """Ratio of during-update throughput to overall mean throughput.

    Without pre/post split in the current data we approximate by comparing
    the worst 20% of trial throughputs to the overall mean — a proxy for
    the degradation visible during the update window.

    Returns a value in [0, 1]: 0 = no degradation, 1 = complete degradation.
    """
    throughs = sorted(r.throughput_mean for r in results)
    if not throughs or _mean(throughs) == 0:
        return 0.0
    n_low = max(1, len(throughs) // 5)
    low_mean  = _mean(throughs[:n_low])
    overall   = _mean(throughs)
    return max(0.0, min(1.0, 1.0 - low_mean / overall))


def execution_observed_safe(
    results: list[ExecutionResult],
    max_timeout_rate: float = 0.05,
) -> bool:
    """True when the execution layer observed no safety-relevant failures.

    A trial set is considered 'observed safe' when:
    - No trial was fully aborted.
    - The mean timeout_count per trial is below *max_timeout_rate* fraction.
    """
    if not results:
        return True
    if any(r.update_aborted for r in results):
        return False
    total_timeout_rate = (
        sum(r.timeout_count for r in results)
        / max(sum(1 for _ in results), 1)
    )
    return total_timeout_rate < max_timeout_rate


def save_execution_aggregate(aggregate: dict, path: Path) -> None:
    """Serialise the aggregate dict to JSON, rounding floats for readability."""
    out = {}
    for k, v in aggregate.items():
        if isinstance(v, float):
            out[k] = round(v, 4)
        elif isinstance(v, tuple):
            out[k] = [round(x, 4) for x in v]
        else:
            out[k] = v
    path.write_text(json.dumps(out, indent=2))


def _empty_aggregate() -> dict:
    return {
        "experiment_id": "",
        "strategy":      "",
        "workload":      "",
        "n_trials":      0,
        "update_latency_mean_ms":   0.0,
        "update_latency_std_ms":    0.0,
        "update_latency_ci95":      (0.0, 0.0),
        "update_latency_p95_ms":    0.0,
        "downtime_mean_ms":         0.0,
        "downtime_std_ms":          0.0,
        "downtime_ci95":            (0.0, 0.0),
        "recovery_time_mean_ms":    0.0,
        "cpu_utilization_mean":     0.0,
        "memory_usage_mean_mb":     0.0,
        "response_latency_mean_ms": 0.0,
        "response_latency_p95_ms":  0.0,
        "throughput_mean":          0.0,
        "throughput_degradation":   0.0,
        "context_switches_mean":    0.0,
        "aborted_rate":             0.0,
        "timeout_rate":             0.0,
        "error_rate":               0.0,
        "drop_rate":                0.0,
    }
