"""
Module 3 — Statistical Analyser

Aggregates SimResult trials into AggregateResult objects, computes the
Composite Safety Score (CSS) with min-max normalisation across all configs,
evaluates RTA prediction accuracy (RQ4), and produces all five paper figures.

Section references:
  7.2  — trial aggregation and miss-rate calculation
  7.3  — CSS formula and weight sensitivity
  7.4  — RTA prediction accuracy / confusion matrix
  7.5  — figures produced
  8.3  — CSS weight variants
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; must precede pyplot import
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from models import AggregateResult, ExperimentConfig, RTAResult, SimResult


# ── Aggregation ───────────────────────────────────────────────────────────────

def _ci95_pair(arr: np.ndarray) -> tuple[float, float]:
    """Return (lower, upper) 95 % CI bounds (normal approximation)."""
    n    = len(arr)
    mean = float(arr.mean())
    if n <= 1:
        return (mean, mean)
    hw = 1.96 * float(arr.std()) / math.sqrt(n)
    return (mean - hw, mean + hw)


def aggregate_trials(
    cfg:        ExperimentConfig,
    results:    list[SimResult],
    rta_result: RTAResult,
) -> AggregateResult:
    """Compute per-config statistics from a list of trial SimResults (§7.2).

    miss_rate is computed per trial (misses / activations) then averaged,
    making it comparable across load conditions with different activation counts.
    css_score is initialised to 0.0 and populated by compute_css_scores().
    """
    latencies  = np.array([r.latency_ms         for r in results], dtype=float)
    unavails   = np.array([r.unavailability_ms   for r in results], dtype=float)
    miss_rates = np.array(
        [r.hard_deadline_misses / max(r.hard_activations, 1) for r in results],
        dtype=float,
    )
    aborted_rate = float(sum(1 for r in results if r.update_aborted) / max(len(results), 1))
    cv_violation_rate = float(
        sum(1 for r in results if r.control_value_violations > 0) / max(len(results), 1)
    )

    # Monitor coverage: fraction of ground-truth violations the monitor detected.
    total_gt_misses   = sum(r.hard_deadline_misses for r in results)
    total_mon_misses  = sum(r.monitor_detected_deadline_misses for r in results)
    total_gt_cv       = sum(r.control_value_violations for r in results)
    total_mon_cv      = sum(r.monitor_detected_cv_violations for r in results)

    mon_cov_deadline = (
        total_mon_misses / total_gt_misses if total_gt_misses > 0 else 1.0
    )
    mon_cov_cv = (
        total_mon_cv / total_gt_cv if total_gt_cv > 0 else 1.0
    )

    return AggregateResult(
        experiment_id=       cfg.experiment_id,
        strategy=            cfg.strategy,
        load=                cfg.load,
        n_trials=            len(results),
        latency_mean=        float(latencies.mean()),
        latency_std=         float(latencies.std()),
        latency_ci95=        _ci95_pair(latencies),
        latency_p5=          float(np.percentile(latencies, 5)),
        latency_p95=         float(np.percentile(latencies, 95)),
        unavail_mean=        float(unavails.mean()),
        unavail_ci95=        _ci95_pair(unavails),
        miss_rate_mean=      float(miss_rates.mean()),
        miss_rate_ci95=      _ci95_pair(miss_rates),
        css_score=           0.0,
        rta_predicted_unsafe=not rta_result.schedulable,
        sim_observed_unsafe= any(r.safety_violation for r in results),
        update_aborted_rate= aborted_rate,
        control_violation_rate= cv_violation_rate,
        monitor_coverage_deadline= mon_cov_deadline,
        monitor_coverage_cv= mon_cov_cv,
    )


# ── Composite Safety Score ────────────────────────────────────────────────────

_DEFAULT_WEIGHTS: dict[str, float] = {
    "deadline":    0.50,   # primary safety concern — unchanged
    "unavail":     0.25,   # reduced from 0.30 to accommodate abort_rate
    "latency_var": 0.15,   # reduced from 0.20 to accommodate abort_rate
    "abort_rate":  0.10,   # new — update effectiveness; non-zero only for
                           # versioned execution when shadow validation fails
}

# Section 8.3 — four weight vectors for sensitivity analysis.
# All variants include abort_rate; weights sum to 1.0 in each case.
_CSS_WEIGHT_VARIANTS: dict[str, dict[str, float]] = {
    "default":        {"deadline": 0.50, "unavail": 0.25, "latency_var": 0.15, "abort_rate": 0.10},
    "availability":   {"deadline": 0.20, "unavail": 0.55, "latency_var": 0.15, "abort_rate": 0.10},
    "predictability": {"deadline": 0.30, "unavail": 0.15, "latency_var": 0.45, "abort_rate": 0.10},
    "equal":          {"deadline": 0.25, "unavail": 0.25, "latency_var": 0.25, "abort_rate": 0.25},
}


def _minmax(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]; return zeros if all values are equal."""
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def compute_css_scores(
    aggregates: list[AggregateResult],
    weights:    dict[str, float] | None = None,
) -> list[AggregateResult]:
    """Compute CSS via min-max normalisation across all aggregates (§7.3).

    CSS = w_D·norm(D_rate) + w_U·norm(U) + w_L·norm(L_var) + w_A·norm(A_rate)

    where:
      D_rate = hard deadline miss rate       (primary safety signal)
      U      = mean unavailability (ms)      (service continuity)
      L_var  = latency coefficient of variation = std/mean  (predictability)
      A_rate = update abort rate             (update effectiveness)

    abort_rate is non-zero only for versioned execution when shadow validation
    fails.  Including it prevents strategies with high abort rates from scoring
    artificially well due to zero unavailability.

    All four components are min-max normalised jointly across all configs so
    that scores are comparable regardless of metric scale.  A config that is
    identical to all others on a given component scores 0.0 on that component
    (the _minmax function returns zeros when hi == lo).

    Returns a new list; original AggregateResult objects are not modified.
    """
    if weights is None:
        weights = _DEFAULT_WEIGHTS

    w_D = weights.get("deadline",    0.50)
    w_U = weights.get("unavail",     0.25)
    w_L = weights.get("latency_var", 0.15)
    w_A = weights.get("abort_rate",  0.10)

    d_rates  = np.array([a.miss_rate_mean       for a in aggregates], dtype=float)
    u_means  = np.array([a.unavail_mean         for a in aggregates], dtype=float)
    l_vars   = np.array(
        [a.latency_std / a.latency_mean if a.latency_mean > 1e-9 else 0.0
         for a in aggregates],
        dtype=float,
    )
    a_rates  = np.array([a.update_aborted_rate  for a in aggregates], dtype=float)

    css = (
        w_D * _minmax(d_rates)
        + w_U * _minmax(u_means)
        + w_L * _minmax(l_vars)
        + w_A * _minmax(a_rates)
    )

    return [
        dataclasses.replace(agg, css_score=float(score))
        for agg, score in zip(aggregates, css)
    ]


def css_sensitivity(
    aggregates: list[AggregateResult],
) -> dict[str, list[AggregateResult]]:
    """Compute CSS under all four weight vectors (§8.3)."""
    return {
        name: compute_css_scores(aggregates, w)
        for name, w in _CSS_WEIGHT_VARIANTS.items()
    }


# ── RTA Prediction Accuracy ───────────────────────────────────────────────────

def rta_confusion_matrix(
    aggregates: list[AggregateResult],
) -> dict[str, int]:
    """Count TP/FP/TN/FN between RTA prediction and simulation outcome (§7.4).

    FN (predicted safe, observed unsafe) is the critical failure mode.
    """
    counts: dict[str, int] = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for a in aggregates:
        predicted = a.rta_predicted_unsafe
        observed  = a.sim_observed_unsafe
        if predicted and observed:
            counts["TP"] += 1
        elif predicted and not observed:
            counts["FP"] += 1
        elif not predicted and observed:
            counts["FN"] += 1
        else:
            counts["TN"] += 1
    return counts


# ── Serialisation ─────────────────────────────────────────────────────────────

def save_aggregate(result: AggregateResult, path: Path) -> None:
    """Serialise one AggregateResult to JSON."""
    d = {
        "experiment_id":        result.experiment_id,
        "strategy":             result.strategy,
        "load":                 result.load,
        "n_trials":             result.n_trials,
        "latency_mean_ms":      round(result.latency_mean,    4),
        "latency_std_ms":       round(result.latency_std,     4),
        "latency_ci95":         [round(x, 4) for x in result.latency_ci95],
        "latency_p5_ms":        round(result.latency_p5,      4),
        "latency_p95_ms":       round(result.latency_p95,     4),
        "unavail_mean_ms":      round(result.unavail_mean,    4),
        "unavail_ci95":         [round(x, 4) for x in result.unavail_ci95],
        "miss_rate_mean":       round(result.miss_rate_mean,  6),
        "miss_rate_ci95":       [round(x, 6) for x in result.miss_rate_ci95],
        "css_score":            round(result.css_score,       4),
        "rta_predicted_unsafe": result.rta_predicted_unsafe,
        "sim_observed_unsafe":  result.sim_observed_unsafe,
        "update_aborted_rate":  round(result.update_aborted_rate, 4),
        "control_violation_rate": round(result.control_violation_rate, 4),
        "monitor_coverage_deadline": round(result.monitor_coverage_deadline, 4),
        "monitor_coverage_cv": round(result.monitor_coverage_cv, 4),
    }
    path.write_text(json.dumps(d, indent=2))


def save_trials_csv(results: list[SimResult], path: Path) -> None:
    """Write all trial SimResults to CSV for post-hoc inspection."""
    fields = [
        "experiment_id", "trial", "seed",
        "latency_ms", "unavailability_ms",
        "hard_deadline_misses", "soft_deadline_misses", "hard_activations",
        "safety_violation", "control_value_violations",
        "monitor_detected_deadline_misses", "monitor_detected_cv_violations",
        "update_aborted",
        "cpu_utilisation", "preemption_count",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({field: getattr(r, field) for field in fields})


# ── Figure constants ──────────────────────────────────────────────────────────

_STRATEGY_ORDER: list[str] = ["restart", "quiescence", "livepatch", "versioned"]
_LOAD_ORDER: list[str]     = ["normal", "high", "sat"]
_STRATEGY_LABELS: dict[str, str] = {
    "restart":    "Restart",
    "quiescence": "Quiescence",
    "livepatch":  "Live Patch",
    "versioned":  "Versioned",
}
_LOAD_COLOURS: dict[str, str] = {
    "normal": "#4daf4a",
    "high":   "#ff7f00",
    "sat":    "#e41a1c",
}
# Approximate CPU utilisation per load condition (§3.4)
_LOAD_UTIL: dict[str, float] = {"normal": 0.30, "high": 0.60, "sat": 0.85}


def _agg_index(aggregates: list[AggregateResult]) -> dict[tuple[str, str], AggregateResult]:
    """Index aggregates by (strategy, load) for O(1) lookup."""
    return {(a.strategy, a.load): a for a in aggregates}


# ── Figure 1: Multi-panel metrics overview ────────────────────────────────────

def plot_metrics_overview(
    aggregates:  list[AggregateResult],
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig 1 (§7.5): Mean latency, unavailability, miss rate, and CSS with CI bars."""
    idx        = _agg_index(aggregates)
    strategies = [s for s in _STRATEGY_ORDER if any(a.strategy == s for a in aggregates)]
    loads      = [l for l in _LOAD_ORDER     if any(a.load == l     for a in aggregates)]

    panels = [
        ("Update Latency (ms)",        lambda a: a.latency_mean,   lambda a: a.latency_ci95),
        ("Unavailability (ms)",         lambda a: a.unavail_mean,   lambda a: a.unavail_ci95),
        ("Hard Deadline Miss Rate",     lambda a: a.miss_rate_mean, lambda a: a.miss_rate_ci95),
        ("Composite Safety Score",      lambda a: a.css_score,      None),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    x       = np.arange(len(strategies))
    width   = 0.25
    offsets = np.linspace(
        -(len(loads) - 1) / 2, (len(loads) - 1) / 2, len(loads)
    ) * width

    for ax, (title, val_fn, ci_fn) in zip(axes, panels):
        for offset, load in zip(offsets, loads):
            vals: list[float] = []
            errs: list[float] = []
            for s in strategies:
                agg = idx.get((s, load))
                vals.append(val_fn(agg) if agg else 0.0)
                if ci_fn is not None and agg is not None:
                    lo, hi = ci_fn(agg)
                    errs.append((hi - lo) / 2)
                else:
                    errs.append(0.0)
            ax.bar(
                x + offset, vals, width,
                label=load.capitalize(),
                color=_LOAD_COLOURS[load],
                yerr=errs if any(e > 0 for e in errs) else None,
                capsize=3, alpha=0.85,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels([_STRATEGY_LABELS[s] for s in strategies], rotation=15)
        ax.legend(fontsize=8)

    fig.suptitle("DSU Strategy Performance Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── Figure 2: Representative execution timeline ───────────────────────────────

def plot_strategy_timeline(
    cfg:             ExperimentConfig,
    sim_duration_ms: float       = 200.0,
    output_path:     Path | None = None,
) -> plt.Figure:
    """Fig 2 (§7.5): Scheduled task activation windows for one config (200 ms).

    Uses task periods and average WCET to draw expected activation bars.
    Marks the update trigger; does not replay actual event-level traces.
    """
    periodic = sorted(
        [t for t in cfg.tasks if t.period_ms > 0 and t.criticality != "background"],
        key=lambda t: t.priority,
    )
    colours = {"hard": "#e41a1c", "soft": "#377eb8"}

    fig, ax = plt.subplots(figsize=(12, 0.7 * len(periodic) + 2))

    for row, task in enumerate(periodic):
        t = task.period_ms
        avg_wcet = (task.wcet_normal + task.wcet_high) / 2
        while t <= sim_duration_ms:
            ax.barh(row, avg_wcet, left=t, height=0.6,
                    color=colours[task.criticality],
                    alpha=0.75, edgecolor="black", linewidth=0.4)
            t += task.period_ms

    ax.axvline(cfg.trigger_time_ms, color="purple", linestyle="--",
               linewidth=1.5)
    ax.set_yticks(range(len(periodic)))
    ax.set_yticklabels([t.name for t in periodic], fontsize=9)
    ax.set_xlabel("Simulation time (ms)")
    ax.set_title(
        f"Representative Timeline — {_STRATEGY_LABELS.get(cfg.strategy, cfg.strategy)}"
        f" / {cfg.load}",
        fontsize=10,
    )

    hard_p  = mpatches.Patch(color="#e41a1c", alpha=0.75, label="Hard task")
    soft_p  = mpatches.Patch(color="#377eb8", alpha=0.75, label="Soft task")
    trig_l  = plt.Line2D([0], [0], color="purple", linestyle="--",
                          label=f"Trigger @ {cfg.trigger_time_ms} ms")
    ax.legend(handles=[hard_p, soft_p, trig_l], fontsize=8, loc="upper right")

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── Figure 3: Miss rate vs CPU utilisation ────────────────────────────────────

def plot_miss_rate_vs_utilisation(
    aggregates:  list[AggregateResult],
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig 3 (§7.5): Hard deadline miss rate vs approximate CPU utilisation.

    CPU utilisation is approximated from the load-condition label (§3.4):
    normal ≈ 30 %, high ≈ 60 %, near-saturation ≈ 85 %.
    """
    strategy_styles: dict[str, dict] = {
        "restart":    {"color": "#e41a1c", "marker": "o"},
        "quiescence": {"color": "#377eb8", "marker": "s"},
        "livepatch":  {"color": "#4daf4a", "marker": "^"},
        "versioned":  {"color": "#984ea3", "marker": "D"},
    }

    fig, ax = plt.subplots(figsize=(8, 5))
    strategies = sorted(
        {a.strategy for a in aggregates},
        key=lambda s: _STRATEGY_ORDER.index(s) if s in _STRATEGY_ORDER else 99,
    )

    for strategy in strategies:
        aggs = sorted(
            [a for a in aggregates if a.strategy == strategy],
            key=lambda a: _LOAD_ORDER.index(a.load) if a.load in _LOAD_ORDER else 99,
        )
        utils  = [_LOAD_UTIL.get(a.load, 0.5) for a in aggs]
        misses = [a.miss_rate_mean for a in aggs]
        style  = strategy_styles.get(strategy, {"color": "grey", "marker": "o"})
        ax.plot(utils, misses, label=_STRATEGY_LABELS.get(strategy, strategy),
                linewidth=1.5, markersize=7, **style)

    ax.set_xlabel("Approximate CPU Utilisation", fontsize=10)
    ax.set_ylabel("Hard Deadline Miss Rate", fontsize=10)
    ax.set_title("Deadline Miss Rate vs CPU Utilisation", fontsize=11)
    ax.set_xticks([0.30, 0.60, 0.85])
    ax.set_xticklabels(["Normal\n(~30 %)", "High\n(~60 %)", "Sat.\n(~85 %)"])
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── Figure 4: CSS heatmap ─────────────────────────────────────────────────────

def plot_css_heatmap(
    aggregates:  list[AggregateResult],
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig 4 (§7.5): CSS score heatmap — strategies (rows) × load conditions (cols)."""
    strategies = [s for s in _STRATEGY_ORDER if any(a.strategy == s for a in aggregates)]
    loads      = [l for l in _LOAD_ORDER     if any(a.load == l     for a in aggregates)]
    idx        = _agg_index(aggregates)

    data = np.full((len(strategies), len(loads)), np.nan)
    for r, s in enumerate(strategies):
        for c, l in enumerate(loads):
            agg = idx.get((s, l))
            if agg is not None:
                data[r, c] = agg.css_score

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(data, vmin=0.0, vmax=1.0, cmap="RdYlGn_r", aspect="auto")
    plt.colorbar(im, ax=ax, label="CSS  (0 = safe,  1 = unsafe)")

    ax.set_xticks(range(len(loads)))
    ax.set_xticklabels([l.capitalize() for l in loads])
    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels([_STRATEGY_LABELS[s] for s in strategies])
    ax.set_title("Composite Safety Score Heatmap", fontsize=11)

    for r in range(len(strategies)):
        for c in range(len(loads)):
            if not np.isnan(data[r, c]):
                ax.text(c, r, f"{data[r, c]:.2f}",
                        ha="center", va="center", fontsize=9, color="black")

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── Figure 6: Cross-layer simulation vs execution comparison ─────────────────

def plot_cross_layer_comparison(
    cross_layer_data: list[dict],
    output_path:      Path | None = None,
) -> plt.Figure:
    """Fig 6: Bar chart comparing simulation vs execution metrics per strategy.

    For each available cross-layer record, plots paired bars for:
      - Update latency (ms)
      - Downtime / unavailability (ms)
      - Timeout/miss rate

    Deviation annotations are shown above each bar pair.
    """
    if not cross_layer_data:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No cross-layer data available",
                ha="center", va="center", transform=ax.transAxes)
        if output_path is not None:
            fig.savefig(output_path, dpi=150, bbox_inches="tight")
        return fig

    # Build per-strategy paired values
    labels: list[str] = []
    sim_latencies:  list[float] = []
    exec_latencies: list[float] = []
    sim_downtimes:  list[float] = []
    exec_downtimes: list[float] = []
    fidelities:     list[float] = []

    for record in cross_layer_data:
        sim  = record.get("simulation", {})
        exc  = record.get("execution",  {})
        div  = record.get("divergence", {})
        strategy = sim.get("strategy", "?")
        load     = sim.get("load", "")
        labels.append(f"{_STRATEGY_LABELS.get(strategy, strategy)}\n/{load}")
        sim_latencies.append(float(sim.get("latency_mean_ms", 0.0)))
        exec_latencies.append(float(exc.get("update_latency_mean_ms", 0.0)))
        sim_downtimes.append(float(sim.get("unavail_mean_ms", 0.0)))
        exec_downtimes.append(float(exc.get("downtime_mean_ms", 0.0)))
        fidelities.append(float(div.get("fidelity", 0.0)))

    n      = len(labels)
    x      = np.arange(n)
    width  = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(max(10, n * 2), 5))

    for ax, (sim_vals, exec_vals, title, unit) in zip(
        axes,
        [
            (sim_latencies,  exec_latencies, "Update Latency",       "ms"),
            (sim_downtimes,  exec_downtimes,  "Downtime / Unavail.", "ms"),
        ],
    ):
        bars_sim  = ax.bar(x - width / 2, sim_vals,  width, label="Simulation",
                           color="#4393c3", alpha=0.85)
        bars_exec = ax.bar(x + width / 2, exec_vals, width, label="Execution",
                           color="#d6604d", alpha=0.85)

        # Deviation annotation above each pair
        for i, (sv, ev) in enumerate(zip(sim_vals, exec_vals)):
            denom = max(abs(sv), 1e-9)
            dev_pct = abs(sv - ev) / denom * 100
            y_top = max(sv, ev) * 1.05
            ax.text(x[i], y_top, f"{dev_pct:.0f}%", ha="center",
                    fontsize=7, color="black")

        ax.set_title(f"{title} ({unit})", fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=8)
        ax.set_ylabel(unit)

    # Fidelity sub-title
    if fidelities:
        mean_fid = sum(fidelities) / len(fidelities)
        fig.suptitle(
            f"Simulation vs Execution Layer Comparison  "
            f"(mean fidelity = {mean_fid:.2f})",
            fontsize=11, fontweight="bold",
        )

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig


# ── Figure 5: RTA confusion matrix ───────────────────────────────────────────

def plot_rta_confusion_matrix(
    aggregates:  list[AggregateResult],
    output_path: Path | None = None,
) -> plt.Figure:
    """Fig 5 (§7.5): RTA prediction vs simulation outcome — 2×2 confusion matrix."""
    cm = rta_confusion_matrix(aggregates)

    # Layout: rows = predicted, cols = observed
    # [0,0]=TN  [0,1]=FP
    # [1,0]=FN  [1,1]=TP
    grid   = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
    labels = [
        ["TN\n(correct safe)",    "FP\n(over-conservative)"],
        ["FN\n(missed unsafe!)",  "TP\n(correct unsafe)"],
    ]
    cell_colours = [
        ["#4daf4a", "#ff7f00"],   # TN=green, FP=amber
        ["#e41a1c", "#4daf4a"],   # FN=red (critical), TP=green
    ]

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_aspect("equal")

    for r in range(2):
        for c in range(2):
            rect = plt.Rectangle((c, 1 - r), 1, 1,
                                  color=cell_colours[r][c], alpha=0.55)
            ax.add_patch(rect)
            ax.text(c + 0.5, 1 - r + 0.65, str(grid[r][c]),
                    ha="center", va="center", fontsize=18, fontweight="bold")
            ax.text(c + 0.5, 1 - r + 0.25, labels[r][c],
                    ha="center", va="center", fontsize=7.5)

    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["Observed Safe", "Observed Unsafe"])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Predicted Unsafe", "Predicted Safe"])
    ax.set_xlabel("Simulation Outcome", fontsize=10)
    ax.set_ylabel("RTA Prediction", fontsize=10)
    ax.set_title("RTA Prediction vs Simulation Outcome (§RQ4)", fontsize=11)

    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    return fig
