"""
Execution layer — Experiment lifecycle orchestrator.

This is the execution layer's equivalent of src/run_experiment.py.
Per-trial lifecycle (guide §4.1):

  1. Initialize isolation environment.
  2. Launch target system via launcher.py.
  3. Start monitoring via monitor.py.
  4. Warm-up phase (warmup_sec).
  5. Start workload generation via workload.py.
  6. Wait for update trigger (trigger_after_sec).
  7. Apply update via updater.py.
  8. Continue workload until duration_sec expires.
  9. Stop monitoring, stop workload, shut down the system.
  10. Serialize ExecutionResult and all EventRecords to JSON.

Each trial runs with seed = trial_index.  Results are written to:
  <output_dir>/exec_trial_<N>.json
  <output_dir>/exec_trial_<N>_events.json
  <output_dir>/exec_trial_<N>_metrics.csv

run_execution_trials() returns all ExecutionResult objects for downstream
analysis and cross-layer comparison.
"""
from __future__ import annotations

import json
import sys
import os
import time
import traceback
from pathlib import Path

# Allow importing from src/ alongside execution/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models import ExecutionConfig, ExecutionResult, ExperimentConfig

from events import EventLogger
from launcher import ProcessHandle, start as launcher_start, stop as launcher_stop
from monitor import Monitor
from updater import apply as updater_apply
from workload import make_workload


# ---------------------------------------------------------------------------
# Single-trial runner
# ---------------------------------------------------------------------------

def _run_trial(
    cfg: ExperimentConfig,
    exec_cfg: ExecutionConfig,
    trial_idx: int,
    output_dir: Path,
) -> ExecutionResult:
    """Execute one full trial; write output files; return ExecutionResult."""
    logger = EventLogger()
    logger.emit("trial_start", "orchestrator", trial=trial_idx, seed=trial_idx)

    handle: ProcessHandle | None = None
    workload = None
    mon: Monitor | None = None

    try:
        # ── 1. Launch system ────────────────────────────────────────────────
        handle = launcher_start(exec_cfg, exec_cfg.baseline_path, logger)

        # ── 2. Start monitor ────────────────────────────────────────────────
        mon = Monitor(
            pid=handle.pid,
            sample_interval_ms=exec_cfg.sample_interval_ms,
            collect_perf=exec_cfg.collect_perf,
        )
        mon.start()

        # ── 3. Warm-up ──────────────────────────────────────────────────────
        logger.emit("warmup_start", "orchestrator", warmup_sec=exec_cfg.warmup_sec)
        time.sleep(exec_cfg.warmup_sec)
        logger.emit("warmup_done", "orchestrator")

        # ── 4. Start workload ───────────────────────────────────────────────
        workload = make_workload(
            exec_cfg.workload_type,
            seed=trial_idx + exec_cfg.seed,
            request_rate=exec_cfg.request_rate,
            concurrency=exec_cfg.concurrency,
        )
        workload.start()
        logger.emit("workload_start", "orchestrator", type=exec_cfg.workload_type)

        # ── 5. Pre-update phase ─────────────────────────────────────────────
        time.sleep(exec_cfg.trigger_after_sec)

        # ── 6. Apply update ─────────────────────────────────────────────────
        logger.emit("update_trigger", "orchestrator")
        mon.mark_update_window_start()
        outcome = updater_apply(
            handle,
            exec_cfg,
            logger,
            strategy=cfg.strategy,
            n_validate=cfg.n_validate,
        )
        mon.mark_update_window_end()

        # Updater may return a new handle (restart / versioned promotion)
        if outcome.new_handle is not None:
            handle = outcome.new_handle

        # ── 7. Post-update phase ────────────────────────────────────────────
        remaining = exec_cfg.duration_sec - exec_cfg.trigger_after_sec - exec_cfg.warmup_sec
        if remaining > 0:
            time.sleep(remaining)

    except Exception as exc:
        logger.emit("trial_error", "orchestrator", error=str(exc),
                    traceback=traceback.format_exc())
        # Return a zeroed-out result with update_aborted=True so upstream
        # analysis can still aggregate without crashing.
        outcome = _zeroed_outcome(aborted=True)

    finally:
        # ── 8. Teardown ─────────────────────────────────────────────────────
        if workload is not None:
            workload.stop()
        if mon is not None:
            mon.stop()
        if handle is not None:
            try:
                launcher_stop(handle, logger)
            except Exception:
                pass

    logger.emit("trial_end", "orchestrator", trial=trial_idx)

    # ── 9. Collect metrics ──────────────────────────────────────────────────
    wm = workload.get_metrics() if workload is not None else _empty_workload_metrics()
    mm = mon.get_summary()      if mon      is not None else _empty_monitor_summary()

    result = ExecutionResult(
        experiment_id=              cfg.experiment_id,
        strategy=                   cfg.strategy,
        workload=                   exec_cfg.workload_type,
        seed=                       trial_idx,
        update_latency_ms=          outcome.update_latency_ms,
        downtime_ms=                outcome.downtime_ms,
        recovery_time_ms=           outcome.recovery_time_ms,
        cpu_utilization_mean=       mm["cpu_utilization_mean"],
        memory_usage_mean_mb=       mm["memory_usage_mean_mb"],
        response_latency_mean_ms=   wm["response_latency_mean_ms"],
        response_latency_p95_ms=    wm["response_latency_p95_ms"],
        throughput_mean=            wm["throughput_mean"],
        dropped_requests=           wm["dropped_requests"],
        timeout_count=              wm["timeout_count"],
        error_count=                wm["error_count"],
        context_switches=           mm["context_switches"],
        update_aborted=             outcome.update_aborted,
    )

    # ── 10. Write output files ──────────────────────────────────────────────
    prefix = output_dir / f"exec_trial_{trial_idx}"
    _write_result_json(result, prefix.with_suffix(".json"))
    logger.flush(Path(str(prefix) + "_events.json"))
    if mon is not None:
        mon.write_csv(Path(str(prefix) + "_metrics.csv"))

    return result


# ---------------------------------------------------------------------------
# Multi-trial entry point
# ---------------------------------------------------------------------------

def run_execution_trials(
    cfg: ExperimentConfig,
    exec_cfg: ExecutionConfig,
    output_dir: Path,
) -> list[ExecutionResult]:
    """Run exec_cfg.trials execution trials; return all ExecutionResults."""
    results: list[ExecutionResult] = []
    for i in range(exec_cfg.trials):
        print(f"  [EXEC]  trial {i + 1}/{exec_cfg.trials}...", end=" ", flush=True)
        try:
            result = _run_trial(cfg, exec_cfg, trial_idx=i, output_dir=output_dir)
            results.append(result)
            status = "aborted" if result.update_aborted else "ok"
            print(f"{status}  (latency={result.update_latency_ms:.1f} ms)")
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
    return results


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _write_result_json(result: ExecutionResult, path: Path) -> None:
    d = {
        "experiment_id":            result.experiment_id,
        "strategy":                 result.strategy,
        "workload":                 result.workload,
        "seed":                     result.seed,
        "update_latency_ms":        round(result.update_latency_ms,        4),
        "downtime_ms":              round(result.downtime_ms,              4),
        "recovery_time_ms":         round(result.recovery_time_ms,         4),
        "cpu_utilization_mean":     round(result.cpu_utilization_mean,     4),
        "memory_usage_mean_mb":     round(result.memory_usage_mean_mb,     4),
        "response_latency_mean_ms": round(result.response_latency_mean_ms, 4),
        "response_latency_p95_ms":  round(result.response_latency_p95_ms,  4),
        "throughput_mean":          round(result.throughput_mean,           4),
        "dropped_requests":         result.dropped_requests,
        "timeout_count":            result.timeout_count,
        "error_count":              result.error_count,
        "context_switches":         result.context_switches,
        "update_aborted":           result.update_aborted,
    }
    path.write_text(json.dumps(d, indent=2))


# ---------------------------------------------------------------------------
# Fallback zero-values for error paths
# ---------------------------------------------------------------------------

class _ZeroedOutcome:
    update_latency_ms = 0.0
    downtime_ms       = 0.0
    recovery_time_ms  = 0.0
    update_aborted    = True
    new_handle        = None


def _zeroed_outcome(aborted: bool = True) -> _ZeroedOutcome:
    o = _ZeroedOutcome()
    o.update_aborted = aborted
    return o


def _empty_workload_metrics() -> dict:
    return {
        "response_latency_mean_ms": 0.0,
        "response_latency_p95_ms":  0.0,
        "throughput_mean":          0.0,
        "dropped_requests":         0,
        "timeout_count":            0,
        "error_count":              0,
    }


def _empty_monitor_summary() -> dict:
    return {
        "cpu_utilization_mean": 0.0,
        "memory_usage_mean_mb": 0.0,
        "context_switches":     0,
    }
