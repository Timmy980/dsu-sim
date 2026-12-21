"""
Module 2 — Behavioural Simulator

SimPy discrete-event simulation of task execution and DSU strategy behaviour.
Each trial is an independent SimPy environment seeded by the trial index.

Architecture
------------
- One SimPy PreemptiveResource (capacity=1) models the single CPU.
- Each periodic task runs as a SimPy process following the template in
  Section 6.1.  Soft/hard distinction and DSU flags are wired in here;
  the strategy processes (Phase 4) manipulate the flags without touching
  the task process itself.
- Strategy processes share mutable SimFlags with task processes.
- Convergence check (Section 7.1) terminates the trial loop early when
  the 95% CI for latency and miss rate has stabilised to within 2%.
"""
from __future__ import annotations

import math
from typing import Generator

import numpy as np
import simpy
from scipy.stats import truncnorm as sp_truncnorm

from models import ExperimentConfig, RTAResult, SimResult, TaskSpec
from rta import wcet_for_load
from random_streams import activation_draw

# ── Convergence parameters ────────────────────────────────────
_CONVERGENCE_WINDOW = 10      # check every N trials
_CONVERGENCE_MIN = 30         # never stop before this many trials
_CONVERGENCE_THRESHOLD = 0.02 # 2 % relative change considered stable


# ── WCET sampling ────────────────────────────────────────────────────────────

def sample_wcet(task: TaskSpec, rng: np.random.Generator, load: str) -> float:
    """Draw an execution time from truncated-normal(BCET, WCET) for *load*.

    mean  = (BCET + WCET) / 2
    sigma = (WCET - BCET) / 4   → ~95 % of draws within [BCET, WCET]
    """
    lo = task.bcet_ms
    hi = wcet_for_load(task, load)
    if hi <= lo:
        return lo

    mean  = (lo + hi) / 2.0
    sigma = (hi - lo) / 4.0
    a = (lo - mean) / sigma   # standard-normal lower bound
    b = (hi - mean) / sigma   # standard-normal upper bound

    # Use rng for reproducibility; avoid PPF edge singularities
    u = float(np.clip(rng.uniform(), 1e-9, 1.0 - 1e-9))
    return float(sp_truncnorm.ppf(u, a, b, loc=mean, scale=sigma))


# ── Metrics accumulator ───────────────────────────────────────────────────────

class Metrics:
    """Accumulates all per-trial metrics (Section 6.4).

    Two levels of violation tracking:
      Ground truth — recorded by the tasks themselves at the instant a
        violation occurs.  These are the authoritative safety metrics.
      Monitor-detected — recorded by the Monitor task when it executes and
        inspects shared system state.  Comparing the two reveals whether the
        monitor's period and priority are sufficient for reliable detection.
    """

    def __init__(self) -> None:
        self.latency_ms:           float = 0.0
        self.unavailability_ms:    float = 0.0
        self.hard_deadline_misses: int   = 0
        self.soft_deadline_misses: int   = 0
        self.hard_activations:     int   = 0
        self.safety_violation:     bool  = False
        self.control_value_violations: int = 0
        self.update_aborted:       bool  = False
        self.preemption_count:     int   = 0

        # Monitor-detected subset of ground-truth violations.
        self.monitor_detected_deadline_misses: int = 0
        self.monitor_detected_cv_violations:   int = 0

        self._cpu_busy:         float        = 0.0
        self._cpu_acquire_time: float | None = None

    # ── CPU busy tracking ────────────────────────────────────────────────────

    def cpu_acquire(self, now: float) -> None:
        self._cpu_acquire_time = now

    def cpu_release(self, now: float) -> None:
        if self._cpu_acquire_time is not None:
            self._cpu_busy += now - self._cpu_acquire_time
            self._cpu_acquire_time = None

    def cpu_utilisation(self, sim_duration: float) -> float:
        if sim_duration <= 0:
            return 0.0
        return round(self._cpu_busy / sim_duration, 4)

    # ── Activation and deadline recording ────────────────────────────────────

    def record_activation(self, criticality: str) -> None:
        if criticality == "hard":
            self.hard_activations += 1

    def record_deadline_miss(self, criticality: str) -> None:
        if criticality == "hard":
            self.hard_deadline_misses += 1
            self.safety_violation = True
        else:
            self.soft_deadline_misses += 1

    def record_control_violation(self) -> None:
        self.control_value_violations += 1
        self.safety_violation = True


# ── Plant state model (Section 4.1 — Control Value Bound) ────────────────────

# Drift rate: control value moves at this rate (per ms) when no control task
# executes.  Chosen so that missing ~2.5 control periods (≈50 ms at T=20 ms)
# drives the value from 0.0 to ±1.0.  Normal operation (one period gap)
# produces a peak drift of 0.4, well within the ±1.0 bound.  A single
# missed period (40 ms gap) reaches 0.8, still within bounds.  Only when
# the control task misses two or more consecutive periods does the value
# breach the bound, creating a meaningful correlation between deadline
# adherence and functional safety violations.
_DRIFT_RATE_PER_MS = 0.02

# Bounds from Section 4.1, equation (1): c_min ≤ c(t) ≤ c_max
_C_MIN = -1.0
_C_MAX =  1.0


class PlantState:
    """Models the continuous control value c(t) from Section 4.1.

    The value drifts linearly away from zero when the control task is not
    executing.  Each successful control task activation resets c(t) toward
    zero, representing correct regulation.  The Monitor task samples c(t)
    and records a safety violation whenever c(t) falls outside [c_min, c_max].

    The drift direction is randomised per trial (via the sign attribute)
    to avoid systematic bias toward one bound.

    Two detection mechanisms:
      peak tracking — after every advance(), if |c(t)| exceeds the bound
        at any point, peak_violation is set.  This is ground truth: it
        catches transient exceedances that a periodic monitor might miss.
      monitor sampling — check_bound() returns the current value at the
        moment the Monitor task runs.  Missed violations between samples
        are visible by comparing ground-truth counts to monitor-detected
        counts.
    """

    def __init__(self, rng: np.random.Generator, drift_rate_per_ms: float = _DRIFT_RATE_PER_MS) -> None:
        if drift_rate_per_ms < 0:
            raise ValueError('drift_rate_per_ms must be non-negative')
        self.drift_rate_per_ms = float(drift_rate_per_ms)
        self.value: float = 0.0
        self.last_update_time: float = 0.0
        # Randomise drift direction per trial
        self.sign: float = 1.0 if rng.random() < 0.5 else -1.0
        # Ground-truth: has the bound been exceeded since last monitor read?
        self.peak_violation: bool = False
        # Count of unread deadline misses (written by tasks, read by monitor)
        self.unread_deadline_misses: int = 0

    def advance(self, now: float) -> None:
        """Advance the plant state to time *now* by applying open-loop drift.

        Also checks whether the value crosses the bound at any point during
        the interval, recording a peak violation if so.  Because drift is
        linear and monotonic between control updates, the extremum is always
        at the endpoint, so checking the final value is exact.
        """
        elapsed = now - self.last_update_time
        if elapsed > 0:
            self.value += self.sign * self.drift_rate_per_ms * elapsed
            self.last_update_time = now
            if self.value < _C_MIN or self.value > _C_MAX:
                self.peak_violation = True

    def control_update(self, now: float) -> None:
        """Called when the primary control task completes: regulate c(t).

        The control task drives the value back toward zero.  A simple
        proportional correction models the effect of a working controller
        without introducing a full PID model (which would add complexity
        without changing the safety-relevant dynamics).
        """
        self.advance(now)
        # Perfect regulation: the controller resets the output to zero.
        self.value = 0.0

    def check_bound(self, now: float) -> bool:
        """Return True if c(t) is within [c_min, c_max], False otherwise.

        Called by the Monitor task at its sampling period.
        """
        self.advance(now)
        return _C_MIN <= self.value <= _C_MAX

    def consume_peak_violation(self) -> bool:
        """Read and clear the peak violation flag (called by the Monitor).

        Returns True if a bound exceedance occurred since the last call,
        regardless of whether the current value is back within bounds.
        """
        violated = self.peak_violation
        self.peak_violation = False
        return violated

    def report_deadline_miss(self) -> None:
        """Called by hard tasks when they miss a deadline."""
        self.unread_deadline_misses += 1

    def consume_deadline_misses(self) -> int:
        """Read and clear the deadline miss counter (called by the Monitor)."""
        count = self.unread_deadline_misses
        self.unread_deadline_misses = 0
        return count


# ── Shared simulation flags ───────────────────────────────────────────────────

class SimFlags:
    """Mutable control state shared between task and strategy processes.

    Task processes read these flags; strategy processes write them.
    All synchronisation events are created fresh per trial.
    """

    def __init__(self, env: simpy.Environment, rng: np.random.Generator, drift_rate_per_ms: float = _DRIFT_RATE_PER_MS) -> None:
        # Restart
        self.suspended: bool = False

        # Quiescence
        self.block_new_activations: bool       = False
        self.active_task_count:     int        = 0
        self.quiescence_event: simpy.Event     = env.event()

        # Versioned Execution
        self.primary_terminated: bool = False

        # Plant state (Section 4.1)
        self.plant: PlantState = PlantState(rng, drift_rate_per_ms)


# ── Preemptive CPU execution primitive ────────────────────────────────────────

def _run_cpu_job(env: simpy.Environment, cpu: simpy.PreemptiveResource,
                 priority: int, execution_ms: float, metrics: Metrics) -> Generator:
    """Execute a CPU job, preserving remaining work across preemptions."""
    remaining = float(execution_ms)
    if remaining < 0:
        raise ValueError("execution_ms must be non-negative")
    while remaining > 1e-12:
        with cpu.request(priority=priority, preempt=True) as req:
            yield req
            started = env.now
            metrics.cpu_acquire(started)
            try:
                yield env.timeout(remaining)
            except simpy.Interrupt:
                elapsed = max(0.0, env.now - started)
                remaining = max(0.0, remaining - elapsed)
                metrics.cpu_release(env.now)
                metrics.preemption_count += 1
            else:
                metrics.cpu_release(env.now)
                remaining = 0.0


# ── Task process ──────────────────────────────────────────────────────────────

def task_process(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    task:    TaskSpec,
    rng:     np.random.Generator,
    metrics: Metrics,
    flags:   SimFlags,
    cfg:     ExperimentConfig,
    trial_seed: int,
) -> Generator:
    """SimPy process: periodic task.  Runs for the full simulation duration.

    Follows the pseudocode template in Section 6.1, extended with:
    - Activation suppression for Restart (suspended) and Quiescence
      (block_new_activations) strategies.
    - active_task_count tracking for Quiescence quiescence detection.
    - primary_terminated check for Versioned Execution.
    - CPU busy-time and preemption-count recording.
    - Control value regulation (primary control task) and bound
      checking (monitor task).
    """
    is_hard = task.criticality == "hard"
    is_primary_control = is_hard and task.priority == 1
    is_monitor = task.name.lower().startswith("monitor")

    activation_index = 0
    while True:
        # ── Wait for next period activation ─────────────────────────────────
        jitter_rng = activation_draw(trial_seed, task.priority, activation_index, 0)
        jitter = jitter_rng.uniform(0.0, cfg.jitter_max_ms)
        yield env.timeout(task.period_ms + jitter)

        # Versioned Execution: primary stops once shadow has taken over
        if is_primary_control and flags.primary_terminated:
            return

        release_time = env.now
        metrics.record_activation(task.criticality)
        wcet_rng = activation_draw(trial_seed, task.priority, activation_index, 1)
        activation_index += 1

        # ── Strategy-driven activation suppression ───────────────────────────
        if is_hard and flags.suspended:
            continue
        if is_hard and flags.block_new_activations:
            continue

        exec_time = sample_wcet(task, wcet_rng, cfg.load)

        # ── Quiescence: track how many hard tasks are executing ───────────────
        if is_hard:
            flags.active_task_count += 1

        # ── Execute on CPU ───────────────────────────────────────────────────
        yield env.process(_run_cpu_job(
            env, cpu, task.priority, exec_time + cfg.ctx_switch_ms, metrics
        ))

        # ── Update active count; signal quiescence if reached ────────────────
        if is_hard:
            flags.active_task_count -= 1
            if (flags.block_new_activations
                    and flags.active_task_count == 0
                    and not flags.quiescence_event.triggered):
                flags.quiescence_event.succeed()

        # ── Deadline check ───────────────────────────────────────────────────
        # Ground-truth recording: the task itself knows whether it missed.
        # Hard deadline misses are also written to shared plant state so the
        # Monitor task can observe them when it next runs.
        if task.deadline_ms > 0:
            if env.now - release_time > task.deadline_ms:
                metrics.record_deadline_miss(task.criticality)
                if is_hard:
                    flags.plant.report_deadline_miss()

        # ── Control value regulation ───────────────────────────
        # The primary control task drives c(t) back to zero on each
        # successful completion, modelling correct closed-loop regulation.
        if is_primary_control:
            flags.plant.control_update(env.now)

        # ── Monitor: evaluate safety invariants ────────────────
        # The monitor task performs two checks each period:
        #   1. Control value bound — samples c(t) and checks [c_min, c_max].
        #      Also reads the peak violation flag to catch any transient
        #      exceedance that occurred between samples.
        #   2. Deadline adherence — reads and clears the unread deadline
        #      miss counter written by hard tasks.
        # Ground-truth violations (from peak tracking and direct task
        # recording) are always captured.  Monitor-detected counts may be
        # lower if the monitor is delayed or starved under high load.
        if is_monitor:
            # Invariant 1: control value bound
            bound_ok = flags.plant.check_bound(env.now)
            peak_violated = flags.plant.consume_peak_violation()

            if peak_violated:
                # Ground truth: the bound was breached at some point
                metrics.record_control_violation()
            if not bound_ok:
                # Monitor directly observes an active exceedance
                metrics.monitor_detected_cv_violations += 1
                if not peak_violated:
                    # Peak wasn't already recorded (edge case: violation
                    # started exactly at this sample), record ground truth
                    metrics.record_control_violation()

            # Invariant 2: deadline adherence
            missed = flags.plant.consume_deadline_misses()
            metrics.monitor_detected_deadline_misses += missed


# ── Shadow task for Versioned Execution ──────────────────────────────────────

def _shadow_task_process(
    env:          simpy.Environment,
    cpu:          simpy.PreemptiveResource,
    primary:      TaskSpec,
    rng:          np.random.Generator,
    metrics:      Metrics,
    flags:        SimFlags,
    cfg:          ExperimentConfig,
    trigger_time: float,
    trial_seed: int,
) -> Generator:
    """Shadow control task for Versioned Execution.

    Runs for n_validate periods at one priority level below the primary.
    On success sets flags.primary_terminated and records latency from the
    real SimPy clock.  On deadline miss sets metrics.update_aborted and
    exits; latency is still recorded up to the abort point.
    """
    shadow_priority = primary.priority + 1
    shadow_stream_priority = 100000 + primary.priority
    activation_index = 0

    for _ in range(cfg.n_validate):
        jitter = activation_draw(trial_seed, shadow_stream_priority, activation_index, 0).uniform(0.0, cfg.jitter_max_ms)
        yield env.timeout(primary.period_ms + jitter)

        release_time = env.now
        exec_time = sample_wcet(primary, activation_draw(trial_seed, shadow_stream_priority, activation_index, 1), cfg.load)
        activation_index += 1

        yield env.process(_run_cpu_job(
            env, cpu, shadow_priority, exec_time + cfg.ctx_switch_ms, metrics
        ))

        if env.now - release_time > primary.deadline_ms:
            metrics.update_aborted = True
            metrics.latency_ms     = env.now - trigger_time
            return

        # Shadow produces valid control output during validation.
        flags.plant.control_update(env.now)

    flags.primary_terminated = True
    metrics.latency_ms        = env.now - trigger_time

    # ── Post-update: continue as the replacement control task ────────────
    # After successful validation the shadow becomes the new primary.
    # It continues executing at the primary's priority and period for the
    # remainder of the simulation, maintaining plant regulation.
    while True:
        jitter = activation_draw(trial_seed, shadow_stream_priority, activation_index, 0).uniform(0.0, cfg.jitter_max_ms)
        yield env.timeout(primary.period_ms + jitter)

        exec_time = sample_wcet(primary, activation_draw(trial_seed, shadow_stream_priority, activation_index, 1), cfg.load)
        activation_index += 1

        yield env.process(_run_cpu_job(
            env, cpu, primary.priority, exec_time + cfg.ctx_switch_ms, metrics
        ))

        flags.plant.control_update(env.now)


# ── Strategy processes ────────────────────────────────────────────────────────

def _restart_process(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    cfg:     ExperimentConfig,
    metrics: Metrics,
    flags:   SimFlags,
    rng:     np.random.Generator,
) -> Generator:
    """Suspend all hard tasks, apply update, resume.

    Procedure:
      1. Set suspended flag — tasks will skip future activations.
      2. Drain any currently-executing hard task: request the CPU at the
         lowest priority (9999) so we never preempt a running task; we
         simply wait until the CPU becomes free naturally.
      3. Apply the update (update_wcet_ms of simulated CPU time).
      4. Release flag; record metrics from real SimPy clock readings.

    latency = drain_wait + update_wcet_ms
    unavailability = drain_wait + update_wcet_ms
    """
    update_start = env.now
    flags.suspended = True

    # Drain: acquire CPU only after any running task finishes.
    yield env.process(_run_cpu_job(env, cpu, 9999, cfg.update_wcet_ms, metrics))

    flags.suspended = False

    elapsed = env.now - update_start
    metrics.unavailability_ms = elapsed
    metrics.latency_ms        = elapsed


def _quiescence_process(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    cfg:     ExperimentConfig,
    metrics: Metrics,
    flags:   SimFlags,
    rng:     np.random.Generator,
) -> Generator:
    """Block new activations, wait for quiescence, apply update.

    Procedure:
      1. Record block_start and raise block_new_activations flag.
      2. Re-create the quiescence_event so it is untriggered regardless of
         any prior state (guards against stale events from earlier in the
         same trial).
      3. If hard tasks are already all idle (active_task_count == 0) proceed
         immediately; otherwise yield on quiescence_event, which task_process
         will trigger when the last active hard task completes.
      4. Apply update, then clear the flag.  Metrics are measured from
         real SimPy clock readings.

    unavailability = update_wcet_ms
    latency        = quiescence_wait + update_wcet_ms
    """
    block_start = env.now
    flags.block_new_activations = True

    # Fresh event: ensures we are not inadvertently already-triggered.
    flags.quiescence_event = env.event()

    if flags.active_task_count > 0:
        yield flags.quiescence_event

    quiescence_wait = env.now - block_start

    # Apply update while hard tasks are idle.
    yield env.process(_run_cpu_job(env, cpu, 9999, cfg.update_wcet_ms, metrics))

    flags.block_new_activations = False
    metrics.unavailability_ms = cfg.update_wcet_ms
    metrics.latency_ms        = quiescence_wait + cfg.update_wcet_ms


def _livepatch_process(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    cfg:     ExperimentConfig,
    metrics: Metrics,
    flags:   SimFlags,
    rng:     np.random.Generator,
) -> Generator:
    """Wait for next safe period boundary of primary task, then apply patch.

    The safe point is the next period boundary of Control-A, but because
    tasks have release jitter we cannot compute this arithmetically.  Instead
    we wait for the CPU to become free at the primary task priority level,
    which naturally aligns with the end of the current execution slice.

    The critical section runs at the same priority as the primary (priority 1)
    so it does not preempt any currently-running task; it simply occupies the
    CPU for patch_cost_ms once the primary finishes its current period.

    unavailability = 0  (primary continues executing up to the patch point)
    latency        = wait_to_safe_point + patch_cost_ms
    """
    patch_start = env.now

    primary = min(
        (t for t in cfg.tasks if t.criticality == "hard"),
        key=lambda t: t.priority,
    )

    # Wait for the next period boundary.  Using the arithmetic boundary as a
    # lower bound timeout first, then acquiring the CPU at primary priority
    # captures jitter: if the primary is still running past the nominal
    # boundary (due to jitter or preemption) we wait for it to finish.
    next_boundary = math.ceil(env.now / primary.period_ms) * primary.period_ms
    nominal_wait  = max(0.0, next_boundary - env.now)
    yield env.timeout(nominal_wait)

    # Acquire CPU at primary task priority — waits for current slice to end.
    yield env.process(_run_cpu_job(env, cpu, primary.priority, cfg.patch_cost_ms, metrics))

    metrics.unavailability_ms = 0.0
    metrics.latency_ms        = env.now - patch_start


def _versioned_process(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    cfg:     ExperimentConfig,
    metrics: Metrics,
    flags:   SimFlags,
    rng:     np.random.Generator,
    trial_seed: int,
) -> Generator:
    """Spawn shadow task; on validation success terminate primary.

    latency is measured from trigger_time to whenever the shadow finishes
    (success or abort), recorded inside _shadow_task_process.
    unavailability = 0 throughout.
    """
    primary = min(
        (t for t in cfg.tasks if t.criticality == "hard"),
        key=lambda t: t.priority,
    )
    trigger_time = env.now
    metrics.unavailability_ms = 0.0
    env.process(
        _shadow_task_process(env, cpu, primary, rng, metrics, flags, cfg, trigger_time, trial_seed)
    )
    yield env.timeout(0)


# ── Strategy dispatcher ───────────────────────────────────────────────────────

def _dispatch_strategy(
    env:     simpy.Environment,
    cpu:     simpy.PreemptiveResource,
    cfg:     ExperimentConfig,
    metrics: Metrics,
    flags:   SimFlags,
    rng:     np.random.Generator,
    trial_seed: int,
) -> Generator:
    """Wait for the configured trigger time, then run the strategy process."""
    yield env.timeout(cfg.trigger_time_ms)

    _strategies = {
        "restart":    _restart_process,
        "quiescence": _quiescence_process,
        "livepatch":  _livepatch_process,
        "versioned":  _versioned_process,
    }
    if cfg.strategy == "versioned":
        yield env.process(_strategies[cfg.strategy](env, cpu, cfg, metrics, flags, rng, trial_seed))
    else:
        yield env.process(_strategies[cfg.strategy](env, cpu, cfg, metrics, flags, rng))


# ── Single-trial runner ───────────────────────────────────────────────────────

def _run_trial(
    cfg:        ExperimentConfig,
    rta_result: RTAResult,
    seed:       int,
) -> SimResult:
    """Run one complete simulation trial; return a populated SimResult."""
    env     = simpy.Environment()
    cpu     = simpy.PreemptiveResource(env, capacity=1)
    rng     = np.random.default_rng(seed)
    metrics = Metrics()
    flags   = SimFlags(env, rng, getattr(cfg, 'plant_drift_rate_per_ms', _DRIFT_RATE_PER_MS))

    # Start all periodic, non-background tasks
    for task in cfg.tasks:
        if task.period_ms > 0 and task.criticality != "background":
            env.process(task_process(env, cpu, task, rng, metrics, flags, cfg, seed))

    # A no-update run is the counterfactual baseline: execute the same
    # periodic workload and plant model, but do not schedule any update.
    if cfg.strategy != "none":
        env.process(_dispatch_strategy(env, cpu, cfg, metrics, flags, rng, seed))

    env.run(until=cfg.sim_duration_ms)

    return SimResult(
        experiment_id=        cfg.experiment_id,
        trial=                seed,
        seed=                 seed,
        latency_ms=           metrics.latency_ms,
        unavailability_ms=    metrics.unavailability_ms,
        hard_deadline_misses= metrics.hard_deadline_misses,
        soft_deadline_misses= metrics.soft_deadline_misses,
        hard_activations=     metrics.hard_activations,
        safety_violation=     metrics.safety_violation,
        control_value_violations= metrics.control_value_violations,
        monitor_detected_deadline_misses= metrics.monitor_detected_deadline_misses,
        monitor_detected_cv_violations=   metrics.monitor_detected_cv_violations,
        update_aborted=       metrics.update_aborted,
        cpu_utilisation=      metrics.cpu_utilisation(cfg.sim_duration_ms),
        preemption_count=     metrics.preemption_count,
    )


# ── Convergence check ─────────────────────────────────────────────────────────

def _converged(results: list[SimResult]) -> bool:
    """Return True when latency CI and miss-rate CI have both stabilised.

    Stability: the 95 % CI half-width changes by less than CONVERGENCE_THRESHOLD
    between the window ending at results[-WINDOW] and results[-1].
    """
    n = len(results)
    if n < _CONVERGENCE_MIN + _CONVERGENCE_WINDOW:
        return False

    latencies  = np.array([r.latency_ms for r in results])
    miss_rates = np.array([
        r.hard_deadline_misses / max(r.hard_activations, 1)
        for r in results
    ])

    def _ci_half(arr: np.ndarray) -> float:
        return 1.96 * arr.std() / math.sqrt(len(arr))

    def _stable(prev: float, curr: float) -> bool:
        if prev == 0.0 and curr == 0.0:
            return True
        if prev == 0.0:
            return False
        return abs(curr - prev) / abs(prev) <= _CONVERGENCE_THRESHOLD

    def _precise_enough(arr: np.ndarray) -> bool:
        """True when the 95 % CI half-width is ≤ THRESHOLD fraction of the mean.

        This checks that our estimate is precise enough, not just that it has
        stopped moving (which trivially happens for any stationary distribution).
        Edge case: if mean ≈ 0 (e.g. zero miss rate), require std = 0 as well.
        """
        mean = arr.mean()
        hw   = 1.96 * arr.std() / math.sqrt(len(arr))
        if abs(mean) < 1e-9:
            return hw < 1e-9
        return hw / abs(mean) <= _CONVERGENCE_THRESHOLD

    return _precise_enough(latencies) and _precise_enough(miss_rates)


# ── Public entry point ────────────────────────────────────────────────────────

def run_simulation(
    cfg:        ExperimentConfig,
    rta_result: RTAResult,
    stop_on_convergence: bool = True,
) -> list[SimResult]:
    """Run trials with optional convergence stopping.

    Paired experiments should set stop_on_convergence=False so both arms
    retain the same complete seed set.
    """
    results: list[SimResult] = []

    for trial in range(cfg.n_trials):
        results.append(_run_trial(cfg, rta_result, seed=trial))

        if (stop_on_convergence
                and len(results) >= _CONVERGENCE_MIN
                and len(results) % _CONVERGENCE_WINDOW == 0
                and _converged(results)):
            break

    return results
