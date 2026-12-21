"""
Orchestration entry point.
Reads one or more YAML config files, runs all three modules in sequence,
and writes results to a timestamped output directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import yaml

from models import ExperimentConfig, ExecutionConfig, TaskSpec

VALID_STRATEGIES = {"none", "restart", "quiescence", "livepatch", "versioned"}
VALID_LOADS = {"normal", "high", "sat"}
VALID_CRITICALITIES = {"hard", "soft", "background"}


# ---------------------------------------------------------------------------
# Config loading and validation
# ---------------------------------------------------------------------------

def load_config(path: Path) -> ExperimentConfig:
    """Parse a YAML config file and return a validated ExperimentConfig."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _parse_and_validate(raw, path)


def _parse_and_validate(raw: dict, source: Path) -> ExperimentConfig:
    errors: list[str] = []

    def require(key: str, parent: dict, context: str) -> object:
        if key not in parent:
            errors.append(f"{context}: missing required field '{key}'")
            return None
        return parent[key]

    experiment_id = require("experiment_id", raw, "root")
    strategy = require("strategy", raw, "root")
    load = require("load", raw, "root")
    n_trials = require("n_trials", raw, "root")
    sim_duration_ms = require("sim_duration_ms", raw, "root")
    trigger_time_ms = require("trigger_time_ms", raw, "root")

    update = raw.get("update", {})
    update_wcet_ms = update.get("wcet_ms", 10)
    n_validate = update.get("n_validate", 3)
    patch_cost_ms = update.get("patch_cost_ms", 0.5)

    scheduler = raw.get("scheduler", {})
    ctx_switch_ms = scheduler.get("ctx_switch_ms", 0.2)
    jitter_max_ms = scheduler.get("jitter_max_ms", 0.5)

    weights_raw = raw.get("css_weights", {})
    css_weights = {
        "deadline":        weights_raw.get("deadline",         0.50),
        "unavail":         weights_raw.get("unavailability",   0.25),
        "latency_var":     weights_raw.get("latency_variance", 0.15),
        "abort_rate":      weights_raw.get("abort_rate",       0.10),
    }

    raw_tasks = require("tasks", raw, "root") or []

    # Optional execution block — absent or enabled:false → None
    execution = _parse_execution_config(raw.get("execution", {}), errors)
    plant = raw.get("plant", {})
    plant_drift_rate_per_ms = float(plant.get("drift_rate_per_ms", 0.02))
    if plant_drift_rate_per_ms < 0:
        errors.append("plant.drift_rate_per_ms must be non-negative")

    # Field-level validation
    if strategy is not None and strategy not in VALID_STRATEGIES:
        errors.append(f"strategy '{strategy}' is not one of {sorted(VALID_STRATEGIES)}")
    if load is not None and load not in VALID_LOADS:
        errors.append(f"load '{load}' is not one of {sorted(VALID_LOADS)}")
    if n_trials is not None and (not isinstance(n_trials, int) or n_trials < 1):
        errors.append(f"n_trials must be a positive integer, got {n_trials!r}")
    if sim_duration_ms is not None and sim_duration_ms <= 0:
        errors.append(f"sim_duration_ms must be positive, got {sim_duration_ms}")
    if trigger_time_ms is not None and trigger_time_ms < 0:
        errors.append(f"trigger_time_ms must be non-negative, got {trigger_time_ms}")

    weight_sum = sum(css_weights.values())
    if abs(weight_sum - 1.0) > 1e-6:
        errors.append(f"css_weights must sum to 1.0, got {weight_sum:.4f}")

    tasks: list[TaskSpec] = []
    if isinstance(raw_tasks, list):
        for i, t in enumerate(raw_tasks):
            task, task_errors = _parse_task(t, i)
            errors.extend(task_errors)
            if task is not None:
                tasks.append(task)
    else:
        errors.append("tasks must be a list")

    if errors:
        lines = "\n  ".join(errors)
        raise ValueError(f"Invalid config '{source}':\n  {lines}")

    return ExperimentConfig(
        experiment_id=str(experiment_id),
        strategy=strategy,
        load=load,
        n_trials=int(n_trials),
        sim_duration_ms=float(sim_duration_ms),
        trigger_time_ms=float(trigger_time_ms),
        update_wcet_ms=float(update_wcet_ms),
        n_validate=int(n_validate),
        patch_cost_ms=float(patch_cost_ms),
        ctx_switch_ms=float(ctx_switch_ms),
        jitter_max_ms=float(jitter_max_ms),
        css_weights=css_weights,
        tasks=tasks,
        execution=execution,
        plant_drift_rate_per_ms=plant_drift_rate_per_ms,
    )


def _parse_task(raw: dict, index: int) -> tuple[TaskSpec | None, list[str]]:
    errors: list[str] = []
    ctx = f"tasks[{index}]"

    required_fields = [
        "name", "priority", "period_ms", "bcet_ms",
        "wcet_normal", "wcet_high", "wcet_sat", "deadline_ms", "criticality",
    ]
    for field in required_fields:
        if field not in raw:
            errors.append(f"{ctx}: missing required field '{field}'")

    if errors:
        return None, errors

    name = raw["name"]
    priority = raw["priority"]
    criticality = raw["criticality"]

    if not isinstance(priority, int) or priority < 1:
        errors.append(f"{ctx} ({name}): priority must be a positive integer, got {priority!r}")
    if criticality not in VALID_CRITICALITIES:
        errors.append(f"{ctx} ({name}): criticality '{criticality}' not in {sorted(VALID_CRITICALITIES)}")
    if raw["bcet_ms"] < 0:
        errors.append(f"{ctx} ({name}): bcet_ms must be non-negative")
    for wcet_key in ("wcet_normal", "wcet_high", "wcet_sat"):
        if raw[wcet_key] < raw["bcet_ms"]:
            errors.append(f"{ctx} ({name}): {wcet_key} ({raw[wcet_key]}) < bcet_ms ({raw['bcet_ms']})")

    if errors:
        return None, errors

    return TaskSpec(
        name=str(name),
        priority=int(priority),
        period_ms=float(raw["period_ms"]),
        bcet_ms=float(raw["bcet_ms"]),
        wcet_normal=float(raw["wcet_normal"]),
        wcet_high=float(raw["wcet_high"]),
        wcet_sat=float(raw["wcet_sat"]),
        deadline_ms=float(raw["deadline_ms"]),
        criticality=str(criticality),
    ), []


def _parse_execution_config(raw: dict, errors: list[str]) -> ExecutionConfig | None:
    """Parse the optional YAML 'execution' block.

    Returns None when the block is absent or enabled is false/missing.
    Validation errors are appended to *errors* (shared with the caller).
    """
    if not raw or not raw.get("enabled", False):
        return None

    isolation = raw.get("isolation", "native")
    if isolation not in ("docker", "native", "vm"):
        errors.append(f"execution.isolation must be docker|native|vm, got {isolation!r}")

    workload_raw = raw.get("workload", {})
    wtype = workload_raw.get("type", "synthetic")
    if wtype not in ("http", "synthetic", "realtime"):
        errors.append(f"execution.workload.type must be http|synthetic|realtime, got {wtype!r}")

    system_raw   = raw.get("system", {})
    update_raw   = raw.get("update", {})
    monitor_raw  = raw.get("monitoring", {})

    return ExecutionConfig(
        enabled=             True,
        isolation=           isolation,
        duration_sec=        int(raw.get("duration_sec", 120)),
        launch_script=       str(system_raw.get("launch_script", "")),
        baseline_path=       str(system_raw.get("baseline_path", "")),
        updated_path=        str(system_raw.get("updated_path", "")),
        workload_type=       wtype,
        workload_generator=  str(workload_raw.get("generator", "")),
        request_rate=        int(workload_raw.get("request_rate", 100)),
        concurrency=         int(workload_raw.get("concurrency", 10)),
        seed=                int(workload_raw.get("seed", 42)),
        trigger_after_sec=   int(update_raw.get("trigger_after_sec", 60)),
        apply_script=        str(update_raw.get("apply_script", "")),
        sample_interval_ms=  int(monitor_raw.get("sample_interval_ms", 100)),
        collect_perf=        bool(monitor_raw.get("collect_perf", False)),
        trials=              int(raw.get("trials", 30)),
        warmup_sec=          int(raw.get("warmup_sec", 10)),
    )


# ---------------------------------------------------------------------------
# Output directory helpers
# ---------------------------------------------------------------------------

def make_output_dir(base: Path, experiment_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = base / f"{experiment_id}_{timestamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Per-experiment pipeline
# ---------------------------------------------------------------------------

def run_experiment(
    cfg:        ExperimentConfig,
    output_dir: Path,
) -> "AggregateResult":
    """Run RTA → simulation → [execution] → aggregation for one config.

    Writes to *output_dir*:
      rta_result.json              — RTA schedulability output
      trials.csv                   — raw per-trial SimResults
      fig_timeline.png             — representative execution timeline
      exec_trial_<N>.json          — per-trial ExecutionResult (if enabled)
      exec_aggregate.json          — execution-layer aggregate (if enabled)
      cross_layer_comparison.json  — sim vs exec divergence (if enabled)

    Returns an AggregateResult with css_score=0.0 (CSS is computed later,
    once all experiments in the batch have been run, by finalise_batch()).
    """
    import matplotlib.pyplot as plt
    from rta import run_rta, save_rta_result
    from simulator import run_simulation
    from analysis import aggregate_trials, save_trials_csv, plot_strategy_timeline

    # 1. Schedulability analysis
    print(f"  [RTA]", end=" ", flush=True)
    rta_result = run_rta(cfg)
    save_rta_result(rta_result, cfg, output_dir / "rta_result.json")
    flag = "schedulable" if rta_result.schedulable else "UNSCHEDULABLE"
    print(f"{flag}  (util={rta_result.utilisation:.2f})")

    # 2. Simulation
    print(f"  [SIM]  {cfg.n_trials} trial(s)...", end=" ", flush=True)
    sim_results = run_simulation(cfg, rta_result)
    save_trials_csv(sim_results, output_dir / "trials.csv")
    print(f"{len(sim_results)} completed")

    # 3. Trial aggregation (css_score placeholder = 0.0)
    agg = aggregate_trials(cfg, sim_results, rta_result)

    # 4. Per-experiment figure
    fig = plot_strategy_timeline(cfg, output_path=output_dir / "fig_timeline.png")
    plt.close(fig)

    # 5. Execution layer (optional)
    if cfg.execution and cfg.execution.enabled:
        _run_execution_phase(cfg, agg, sim_results, output_dir)

    return agg


def _run_execution_phase(
    cfg:         ExperimentConfig,
    agg:         "AggregateResult",
    sim_results: list,
    output_dir:  Path,
) -> None:
    """Run execution trials and cross-layer comparison; write outputs.

    Wrapped in try/except so execution-layer failures never break the
    simulation pipeline.  Errors are printed as warnings to stderr.
    """
    import sys as _sys
    import importlib.util as _ilu
    exec_cfg = cfg.execution
    try:
        # Import execution-layer modules from sibling package.
        # We load execution/analysis.py via importlib so it does not collide
        # with the already-cached src/analysis module in sys.modules.
        import os as _os
        exec_pkg = _os.path.join(_os.path.dirname(__file__), "..", "execution")
        _sys.path.insert(0, exec_pkg)
        from orchestrator import run_execution_trials

        _spec = _ilu.spec_from_file_location(
            "exec_analysis",
            _os.path.join(exec_pkg, "analysis.py"),
        )
        _exec_analysis = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_exec_analysis)
        aggregate_execution_trials = _exec_analysis.aggregate_execution_trials
        save_execution_aggregate    = _exec_analysis.save_execution_aggregate
        execution_observed_safe     = _exec_analysis.execution_observed_safe

        from cross_layer import compute_divergence, write_cross_layer_json

        print(f"  [EXEC] {exec_cfg.trials} trial(s)...")
        exec_results = run_execution_trials(cfg, exec_cfg, output_dir)

        if not exec_results:
            print("  [EXEC] WARNING: no execution trials completed.", file=_sys.stderr)
            return

        exec_agg = aggregate_execution_trials(exec_results)
        save_execution_aggregate(exec_agg, output_dir / "exec_aggregate.json")

        # Cross-layer divergence.
        # Compute mean preemption_count from raw simulation results — it is
        # not aggregated onto AggregateResult, so we derive it here.
        preemption_mean = (
            sum(r.preemption_count for r in sim_results) / len(sim_results)
            if sim_results else 0.0
        )
        sim_extra = {
            "preemption_count": preemption_mean,
        }
        divergence = compute_divergence(agg, exec_agg, sim_extra)
        write_cross_layer_json(
            output_dir / "cross_layer_comparison.json",
            agg,
            exec_agg,
            divergence,
        )
        print(
            f"  [EXEC] done.  fidelity={divergence['fidelity']:.3f}  "
            f"schedulability_error={divergence['schedulability_error']}"
        )

    except Exception as exc:
        import traceback as _tb
        print(
            f"  [EXEC] WARNING: execution phase failed: {exc}\n"
            + _tb.format_exc(),
            file=_sys.stderr,
        )


# ---------------------------------------------------------------------------
# Batch finalisation (CSS + cross-experiment figures)
# ---------------------------------------------------------------------------

def finalise_batch(
    aggregates:  list["AggregateResult"],
    out_dirs:    list[Path],
    summary_dir: Path,
    css_weights: dict[str, float] | None = None,
) -> list["AggregateResult"]:
    """Compute CSS, save aggregates, and write all cross-experiment figures.

    CSS requires min-max normalisation across all configs simultaneously,
    so it cannot be computed per-experiment.  This function is called once,
    after all experiments in the batch have completed.

    Writes to *summary_dir*:
      fig1_overview.png, fig3_miss_rate.png, fig4_heatmap.png,
      fig5_confusion.png, css_sensitivity.json
    Writes aggregate_result.json to each per-experiment output directory.
    """
    import matplotlib.pyplot as plt
    from analysis import (
        compute_css_scores,
        css_sensitivity,
        save_aggregate,
        plot_metrics_overview,
        plot_miss_rate_vs_utilisation,
        plot_css_heatmap,
        plot_rta_confusion_matrix,
    )

    summary_dir.mkdir(parents=True, exist_ok=True)

    # CSS with cross-experiment normalisation
    scored = compute_css_scores(aggregates, css_weights)

    # Save each updated aggregate into its own output directory
    for agg, out_dir in zip(scored, out_dirs):
        save_aggregate(agg, out_dir / "aggregate_result.json")

    # CSS sensitivity analysis (4 weight variants, §8.3)
    variants = css_sensitivity(aggregates)
    sensitivity: dict = {
        name: [
            {
                "experiment_id": a.experiment_id,
                "strategy":      a.strategy,
                "load":          a.load,
                "css_score":     round(a.css_score, 4),
            }
            for a in result_list
        ]
        for name, result_list in variants.items()
    }
    (summary_dir / "css_sensitivity.json").write_text(
        json.dumps(sensitivity, indent=2)
    )

    # Cross-experiment figures
    for fn, fname in [
        (plot_metrics_overview,          "fig1_overview.png"),
        (plot_miss_rate_vs_utilisation,  "fig3_miss_rate.png"),
        (plot_css_heatmap,               "fig4_heatmap.png"),
        (plot_rta_confusion_matrix,      "fig5_confusion.png"),
    ]:
        fig = fn(scored, output_path=summary_dir / fname)
        plt.close(fig)

    # Fig. 6 — cross-layer comparison (only when execution results exist)
    _try_plot_cross_layer(scored, out_dirs, summary_dir)

    return scored


def _try_plot_cross_layer(
    scored:      list,
    out_dirs:    list[Path],
    summary_dir: Path,
) -> None:
    """Plot Fig. 6 if any experiment has cross_layer_comparison.json output."""
    import matplotlib.pyplot as plt
    from analysis import plot_cross_layer_comparison

    cross_layer_data = []
    for out_dir in out_dirs:
        cl_file = out_dir / "cross_layer_comparison.json"
        if cl_file.exists():
            import json as _json
            cross_layer_data.append(_json.loads(cl_file.read_text()))

    if not cross_layer_data:
        return

    try:
        fig = plot_cross_layer_comparison(
            cross_layer_data,
            output_path=summary_dir / "fig6_cross_layer.png",
        )
        plt.close(fig)
    except Exception as exc:
        import sys
        print(f"Warning: could not plot Fig. 6: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="DSU Simulation Framework — run one or more experiments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "configs",
        nargs="+",
        type=Path,
        metavar="CONFIG",
        help="YAML config file(s), or a directory containing *.yaml files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        metavar="DIR",
        help="Base output directory; per-experiment subdirs are created inside it",
    )
    args = parser.parse_args(argv)

    # Expand directories to individual YAML paths
    config_paths: list[Path] = []
    for p in args.configs:
        if p.is_dir():
            config_paths.extend(sorted(p.glob("*.yaml")))
        elif p.suffix in (".yaml", ".yml"):
            config_paths.append(p)
        else:
            print(f"Warning: skipping non-YAML path {p}", file=sys.stderr)

    if not config_paths:
        print("No config files found.", file=sys.stderr)
        sys.exit(1)

    # Load and validate all configs up-front to fail fast on bad input.
    # Also read css_weight_variant directly from the raw YAML — this field is
    # not part of ExperimentConfig but is needed to name sensitivity summary
    # directories without polluting the dataclass.
    configs:         list[ExperimentConfig] = []
    weight_variants: list[str]              = []   # parallel to configs

    for path in config_paths:
        try:
            configs.append(load_config(path))
            with open(path) as _f:
                _raw = yaml.safe_load(_f)
            weight_variants.append(str(_raw.get("css_weight_variant", "default")))
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)

    # Run each experiment
    aggregates:  list = []
    out_dirs:    list[Path] = []

    for i, cfg in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] {cfg.experiment_id}"
              f"  strategy={cfg.strategy}  load={cfg.load}")
        out = make_output_dir(args.output_dir, cfg.experiment_id)
        agg = run_experiment(cfg, out)
        aggregates.append(agg)
        out_dirs.append(out)

    # ── Finalise: CSS normalisation + batch figures ─────────────────────────
    # CSS requires min-max normalisation across a consistent set of experiments.
    # If the batch contains multiple distinct weight vectors (i.e. a sensitivity
    # run mixing S01-default, S04-availability, etc.) we must score each
    # weight-variant group separately — otherwise configs[0]'s weights silently
    # override all others, making the sensitivity comparison meaningless.
    #
    # Detection: group configs by their canonical weight tuple.  A homogeneous
    # batch (all main experiments, all timing sweep) has exactly one group and
    # behaves identically to the old single-pass path.  A heterogeneous batch
    # (sensitivity run) produces one scored table and one summary subdirectory
    # per weight variant.

    def _weight_key(cfg) -> tuple:
        """Stable hashable key for a weight dict."""
        return tuple(sorted(cfg.css_weights.items()))

    # Build ordered groups preserving experiment order within each group
    seen_keys:  list[tuple] = []
    groups:     dict[tuple, list[int]] = {}   # weight_key -> list of indices
    for idx, cfg in enumerate(configs):
        k = _weight_key(cfg)
        if k not in groups:
            seen_keys.append(k)
            groups[k] = []
        groups[k].append(idx)

    is_sensitivity = len(groups) > 1

    if is_sensitivity:
        print(f"\nDetected sensitivity batch: {len(groups)} weight variant(s).")

    all_scored = []
    for k in seen_keys:
        indices   = groups[k]
        grp_aggs  = [aggregates[i] for i in indices]
        grp_dirs  = [out_dirs[i]   for i in indices]
        grp_cfg   = configs[indices[0]]
        grp_weights = grp_cfg.css_weights

        if is_sensitivity:
            # Name the summary dir after the weight variant when known, else
            # fall back to a hash of the weight tuple.
            # Use the variant label read directly from the YAML at load time.
            variant_label = weight_variants[indices[0]]
            summary_dir = args.output_dir / "summary" / str(variant_label)
            print(f"  Finalising variant '{variant_label}' "
                  f"({len(grp_aggs)} experiments)...")
        else:
            summary_dir = args.output_dir / "summary"
            print(f"\nFinalising {len(grp_aggs)} experiment(s)...")

        scored = finalise_batch(grp_aggs, grp_dirs, summary_dir,
                                css_weights=grp_weights)
        all_scored.extend(scored)

    print(f"\nAll done.  Results -> {args.output_dir / 'summary'}")


if __name__ == "__main__":
    main()
