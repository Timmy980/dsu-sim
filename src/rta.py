"""
Module 1 — Schedulability Analyser

Performs fixed-priority response time analysis (RTA) before each simulation
run. Predicts whether the system remains schedulable under the additional load
introduced by each DSU strategy and annotates results with a predicted_unsafe
flag so simulation outcomes can be interpreted in context (RQ4).

Reference: Audsley et al. (1993), "Applying New Scheduling Theory to Static
Priority Pre-emptive Scheduling", Software Engineering Journal.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from models import ExperimentConfig, RTAResult, TaskSpec

# Iteration cap: prevents infinite loops on clearly unschedulable sets.
_MAX_ITER = 1000


# ---------------------------------------------------------------------------
# WCET selector
# ---------------------------------------------------------------------------

def wcet_for_load(task: TaskSpec, load: str) -> float:
    """Return the WCET appropriate for the active load condition."""
    if load == "normal":
        return task.wcet_normal
    if load == "high":
        return task.wcet_high
    if load == "sat":
        return task.wcet_sat
    raise ValueError(f"Unknown load: {load!r}")


# ---------------------------------------------------------------------------
# Core RTA
# ---------------------------------------------------------------------------

def _response_time(
    task: TaskSpec,
    higher_priority: list[TaskSpec],
    wcets: dict[str, float],
    ctx_switch_ms: float,
) -> float:
    """
    Compute worst-case response time for a task via the iterative RTA formula:

        R^(0) = C_i
        R^(n+1) = C_i + sum_{j in hp(i)} ceil(R^(n) / T_j) * (C_j + C_ctx)

    Context-switch overhead is charged once per preemption from each
    higher-priority task j, i.e. ceil(R / T_j) times per j.  This is
    more accurate than a flat per-task constant, which overestimates
    overhead for short-period high-priority tasks and underestimates it
    for tasks with many lower-priority preemptors.

    Iteration stops at convergence or deadline overrun.
    """
    c_i = wcets[task.name]
    deadline = task.deadline_ms

    # The simulator charges one dispatch/context-switch cost to every job.
    c_i += ctx_switch_ms
    r = c_i
    for _ in range(_MAX_ITER):
        # Interference + per-preemption context-switch cost combined
        interference = sum(
            math.ceil(r / hp_task.period_ms) * (wcets[hp_task.name] + ctx_switch_ms)
            for hp_task in higher_priority
        )
        r_next = c_i + interference
        if abs(r_next - r) < 1e-9:
            return r       # converged
        if r_next > deadline:
            return r_next  # unschedulable — return the overrun value
        r = r_next

    return r  # did not converge within cap (treat as overrun at caller)


def _analyse_task_set(
    tasks: list[TaskSpec],
    wcets: dict[str, float],
    ctx_switch_ms: float,
) -> list[dict]:
    """
    Run RTA for every task in priority order (lowest number = highest priority).
    Returns a list of per-task result dicts.
    Only periodic tasks (period_ms > 0) with hard deadlines are analysed;
    sporadic/background tasks are included in the output with schedulable=None.
    """
    sorted_tasks = sorted(tasks, key=lambda t: t.priority)
    results = []

    for task in sorted_tasks:
        if task.period_ms == 0 or task.criticality == "background":
            results.append({
                "name": task.name,
                "wcrt": None,
                "deadline": task.deadline_ms,
                "schedulable": None,
                "note": "sporadic/background — excluded from RTA",
            })
            continue

        higher = [t for t in sorted_tasks if t.priority < task.priority and t.period_ms > 0]
        wcrt = _response_time(task, higher, wcets, ctx_switch_ms)
        schedulable = wcrt <= task.deadline_ms
        results.append({
            "name": task.name,
            "wcrt": round(wcrt, 4),
            "deadline": task.deadline_ms,
            "schedulable": schedulable,
        })

    return results


def _utilisation(tasks: list[TaskSpec], wcets: dict[str, float],
                 ctx_switch_ms: float = 0.0) -> float:
    """CPU utilisation including one dispatch cost per periodic activation."""
    total = 0.0
    for t in tasks:
        if t.period_ms > 0:
            total += (wcets[t.name] + ctx_switch_ms) / t.period_ms
    return round(total, 4)


# ---------------------------------------------------------------------------
# Strategy overhead injection
# ---------------------------------------------------------------------------

def _build_augmented_wcets(cfg: ExperimentConfig) -> dict[str, float]:
    """
    Return a WCET dict that reflects the additional load each DSU strategy
    places on the system during the update window.

    Strategy       | Modelling
    ---------------|---------------------------------------------------------
    restart        | Hard tasks suspended — only Update Manager runs.
                   | Return base WCETs; caller removes hard tasks from analysis.
    quiescence     | Update Manager added as one-shot task (already in task list
                   | as background; its WCET is included via the task list).
                   | No modification to other tasks' WCETs needed.
    livepatch      | 0.5 ms patch cost added to highest-priority task WCET for
                   | one period (modelled as permanent WCET increase).
    versioned      | Shadow task at priority 2 added with same WCET as Control-A.
                   | Modelled by bumping Control-B's effective WCET (same priority
                   | slot) — actually handled by injecting a synthetic task in the
                   | task list passed to the analyser.
    """
    base_wcets = {t.name: wcet_for_load(t, cfg.load) for t in cfg.tasks}

    if cfg.strategy == "livepatch":
        # Add patch cost to the highest-priority task (priority 1 = Control-A)
        primary = min(cfg.tasks, key=lambda t: t.priority)
        base_wcets[primary.name] = base_wcets[primary.name] + cfg.patch_cost_ms

    return base_wcets


def _build_augmented_tasks(cfg: ExperimentConfig) -> list[TaskSpec]:
    """
    Return the task list augmented with any synthetic tasks the strategy adds.

    Versioned execution injects a shadow task at priority 2 (one below the
    primary Control-A at priority 1).

    All tasks whose priority >= shadow_priority are shifted down by one
    before inserting the shadow, giving every task a unique priority slot.
    This is conservative and matches what the simulator actually does (SimPy
    PriorityResource queues tasks with equal priority in arrival order, so a
    strict priority ordering is the correct worst-case assumption).
    """
    tasks = list(cfg.tasks)

    if cfg.strategy == "versioned":
        primary = min(
            (t for t in tasks if t.criticality == "hard"),
            key=lambda t: t.priority,
        )
        shadow_priority = primary.priority + 1

        # Shift all existing tasks at or below the shadow slot down by one.
        shifted = []
        for t in tasks:
            if t.priority >= shadow_priority:
                t = TaskSpec(
                    name=t.name,
                    priority=t.priority + 1,
                    period_ms=t.period_ms,
                    bcet_ms=t.bcet_ms,
                    wcet_normal=t.wcet_normal,
                    wcet_high=t.wcet_high,
                    wcet_sat=t.wcet_sat,
                    deadline_ms=t.deadline_ms,
                    criticality=t.criticality,
                )
            shifted.append(t)

        shadow = TaskSpec(
            name="Shadow-Control-A",
            priority=shadow_priority,
            period_ms=primary.period_ms,
            bcet_ms=primary.bcet_ms,
            wcet_normal=primary.wcet_normal,
            wcet_high=primary.wcet_high,
            wcet_sat=primary.wcet_sat,
            deadline_ms=primary.deadline_ms,
            criticality="hard",
        )
        tasks = shifted + [shadow]

    return tasks


def _tasks_for_strategy(cfg: ExperimentConfig, tasks: list[TaskSpec]) -> list[TaskSpec]:
    """
    Return the task set to analyse for schedulability during the update window.

    Restart
    -------
    Hard tasks are suspended *during* the update, so the update window itself
    is always schedulable (only soft tasks and the Update Manager run).
    The safety-critical question for restart is what happens *after* the update
    completes: all hard tasks resume simultaneously from a synchronous release
    point, which is the worst-case release pattern for FPS analysis.  We
    therefore analyse the full hard-task set at the active load — this is
    exactly what the standard RTA worst-case analysis computes.  Removing hard
    tasks would give a false "safe" verdict for the post-restart phase, which
    is where deadline misses actually occur (as seen in E03).

    All other strategies
    --------------------
    All tasks (plus any synthetic shadow task) are active during the update
    window, so the full augmented task set is analysed unchanged.
    """
    # Restart: analyse the complete set — post-restart synchronous release is
    # the binding constraint, not the (trivially safe) suspension window.
    return tasks


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def run_rta(cfg: ExperimentConfig) -> RTAResult:
    """
    Run pre-update schedulability analysis for the given experiment config.
    Returns an RTAResult; if schedulable is False the simulation should still
    run but results will be annotated with predicted_unsafe=True.
    """
    augmented_tasks = _build_augmented_tasks(cfg)
    active_tasks = _tasks_for_strategy(cfg, augmented_tasks)
    wcets = _build_augmented_wcets(cfg)

    # Extend wcets dict for any synthetic tasks (shadow uses same WCET as primary)
    for t in augmented_tasks:
        if t.name not in wcets:
            wcets[t.name] = wcet_for_load(t, cfg.load)

    task_results = _analyse_task_set(active_tasks, wcets, cfg.ctx_switch_ms)

    schedulable = all(
        r["schedulable"] is True or r["schedulable"] is None
        for r in task_results
    )
    util = _utilisation(active_tasks, wcets, cfg.ctx_switch_ms)

    return RTAResult(
        experiment_id=cfg.experiment_id,
        schedulable=schedulable,
        utilisation=util,
        task_results=task_results,
    )


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------

def rta_result_to_dict(result: RTAResult) -> dict:
    return {
        "experiment_id": result.experiment_id,
        "strategy": None,   # filled in by orchestrator from cfg
        "load": None,
        "schedulable": result.schedulable,
        "utilisation": result.utilisation,
        "tasks": result.task_results,
    }


def save_rta_result(result: RTAResult, cfg: ExperimentConfig, path: Path) -> None:
    """Serialise RTAResult to the JSON schema specified in Section 5.3."""
    out = rta_result_to_dict(result)
    out["strategy"] = cfg.strategy
    out["load"] = cfg.load
    path.write_text(json.dumps(out, indent=2))
