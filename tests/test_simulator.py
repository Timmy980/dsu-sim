"""
Unit tests for the simulator core (simulator.py — Phase 3).

Coverage:
- sample_wcet: bounds, reproducibility, distribution shape
- Metrics: accumulation, CPU utilisation, deadline miss recording
- SimFlags: initial state
- task_process: deadline misses at normal load, activation counting,
  suspended/block flags suppress execution
- run_simulation: single-task no-update golden path, multi-trial independence,
  n_trials respected, SimResult fields populated
- _converged: stability detection
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import simpy

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import ExperimentConfig, RTAResult, TaskSpec
from rta import run_rta
from simulator import (
    Metrics,
    SimFlags,
    _converged,
    _run_trial,
    run_simulation,
    sample_wcet,
    task_process,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_task(
    name="Control-A",
    priority=1,
    period_ms=20.0,
    bcet_ms=3.0,
    wcet=6.0,
    deadline_ms=20.0,
    criticality="hard",
) -> TaskSpec:
    return TaskSpec(
        name=name,
        priority=priority,
        period_ms=period_ms,
        bcet_ms=bcet_ms,
        wcet_normal=wcet,
        wcet_high=wcet * 2,
        wcet_sat=wcet * 3,
        deadline_ms=deadline_ms,
        criticality=criticality,
    )


def make_cfg(
    strategy="quiescence",
    load="normal",
    tasks=None,
    n_trials=1,
    sim_duration_ms=600.0,
    trigger_time_ms=100.0,
    ctx_switch_ms=0.2,
    jitter_max_ms=0.5,
) -> ExperimentConfig:
    default_tasks = [
        TaskSpec("Control-A",     1, 20,  3, 6,  12, 17, 20,  "hard"),
        TaskSpec("Control-B",     2, 40,  2, 4,   8, 12, 40,  "hard"),
        TaskSpec("Sensor-Fusion", 3, 50,  3, 5,   8, 12, 50,  "hard"),
        TaskSpec("Monitor",       4, 100, 4, 8,   8,  8, 100, "soft"),
        TaskSpec("Telemetry",     5, 200, 5, 10, 12, 14, 200, "soft"),
        TaskSpec("Watchdog",      6, 500, 2, 3,   3,  3, 500, "soft"),
        TaskSpec("Update-Manager",7, 0,   0, 10, 10, 10,   0, "background"),
    ]
    return ExperimentConfig(
        experiment_id="TEST",
        strategy=strategy,
        load=load,
        n_trials=n_trials,
        sim_duration_ms=sim_duration_ms,
        trigger_time_ms=trigger_time_ms,
        update_wcet_ms=10.0,
        n_validate=3,
        patch_cost_ms=0.5,
        ctx_switch_ms=ctx_switch_ms,
        jitter_max_ms=jitter_max_ms,
        css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
        tasks=tasks if tasks is not None else default_tasks,
    )


def dummy_rta(cfg: ExperimentConfig) -> RTAResult:
    return RTAResult(
        experiment_id=cfg.experiment_id,
        schedulable=True,
        utilisation=0.3,
        task_results=[],
    )


# ---------------------------------------------------------------------------
# sample_wcet
# ---------------------------------------------------------------------------

class TestSampleWcet:
    def test_returns_value_in_bounds(self):
        task = make_task(bcet_ms=3.0, wcet=6.0)
        rng = np.random.default_rng(0)
        for _ in range(200):
            v = sample_wcet(task, rng, "normal")
            assert 3.0 <= v <= 6.0, f"Out of bounds: {v}"

    def test_equal_bcet_wcet_returns_constant(self):
        task = make_task(bcet_ms=5.0, wcet=5.0)
        rng = np.random.default_rng(0)
        assert sample_wcet(task, rng, "normal") == pytest.approx(5.0)

    def test_reproducible_with_same_seed(self):
        task = make_task()
        v1 = sample_wcet(task, np.random.default_rng(42), "normal")
        v2 = sample_wcet(task, np.random.default_rng(42), "normal")
        assert v1 == v2

    def test_different_seeds_give_different_values(self):
        task = make_task()
        values = {sample_wcet(task, np.random.default_rng(i), "normal") for i in range(50)}
        assert len(values) > 10  # clearly not constant

    def test_uses_correct_load_wcet(self):
        # High-load WCET is 12; all samples must be ≤ 12
        task = make_task(bcet_ms=3.0, wcet=6.0)  # wcet_high = 12
        rng = np.random.default_rng(0)
        for _ in range(200):
            v = sample_wcet(task, rng, "high")
            assert 3.0 <= v <= 12.0

    def test_mean_near_midpoint(self):
        task = make_task(bcet_ms=2.0, wcet=8.0)
        rng = np.random.default_rng(0)
        samples = [sample_wcet(task, rng, "normal") for _ in range(2000)]
        assert abs(np.mean(samples) - 5.0) < 0.2  # midpoint = 5


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_initial_state(self):
        m = Metrics()
        assert m.hard_deadline_misses == 0
        assert m.soft_deadline_misses == 0
        assert m.hard_activations == 0
        assert not m.safety_violation
        assert not m.update_aborted
        assert m.latency_ms == 0.0
        assert m.unavailability_ms == 0.0
        assert m.preemption_count == 0

    def test_cpu_utilisation_zero_before_any_work(self):
        m = Metrics()
        assert m.cpu_utilisation(600.0) == 0.0

    def test_cpu_utilisation_full_busy(self):
        m = Metrics()
        m.cpu_acquire(0.0)
        m.cpu_release(600.0)
        assert m.cpu_utilisation(600.0) == pytest.approx(1.0)

    def test_cpu_utilisation_half_busy(self):
        m = Metrics()
        m.cpu_acquire(0.0)
        m.cpu_release(300.0)
        assert m.cpu_utilisation(600.0) == pytest.approx(0.5)

    def test_cpu_utilisation_multiple_intervals(self):
        m = Metrics()
        m.cpu_acquire(0.0);   m.cpu_release(100.0)
        m.cpu_acquire(200.0); m.cpu_release(300.0)
        assert m.cpu_utilisation(600.0) == pytest.approx(200 / 600, rel=1e-3)

    def test_preemption_count_increments_on_acquire(self):
        m = Metrics()
        m.cpu_acquire(0.0)
        m.cpu_acquire(5.0)
        assert m.preemption_count == 2

    def test_record_activation_hard(self):
        m = Metrics()
        m.record_activation("hard")
        m.record_activation("hard")
        assert m.hard_activations == 2

    def test_record_activation_soft_not_counted(self):
        m = Metrics()
        m.record_activation("soft")
        assert m.hard_activations == 0

    def test_hard_deadline_miss_sets_violation(self):
        m = Metrics()
        m.record_deadline_miss("hard")
        assert m.hard_deadline_misses == 1
        assert m.safety_violation is True

    def test_soft_deadline_miss_no_violation(self):
        m = Metrics()
        m.record_deadline_miss("soft")
        assert m.soft_deadline_misses == 1
        assert not m.safety_violation

    def test_cpu_utilisation_zero_duration_guard(self):
        m = Metrics()
        assert m.cpu_utilisation(0.0) == 0.0


# ---------------------------------------------------------------------------
# SimFlags
# ---------------------------------------------------------------------------

class TestSimFlags:
    def test_initial_state(self):
        env = simpy.Environment()
        f = SimFlags(env)
        assert not f.suspended
        assert not f.block_new_activations
        assert f.active_task_count == 0
        assert not f.primary_terminated
        assert not f.quiescence_event.triggered


# ---------------------------------------------------------------------------
# task_process behaviour via mini simulations
# ---------------------------------------------------------------------------

class TestTaskProcess:
    def _run_mini(self, task, duration=200.0, ctx_switch=0.0, jitter_max=0.0,
                  load="normal", flags_mutator=None):
        """Run a single task in isolation and return (metrics, flags)."""
        cfg = make_cfg(load=load, ctx_switch_ms=ctx_switch,
                       jitter_max_ms=jitter_max,
                       tasks=[task], sim_duration_ms=duration)
        env = simpy.Environment()
        cpu = simpy.PriorityResource(env, capacity=1)
        rng = np.random.default_rng(0)
        metrics = Metrics()
        flags   = SimFlags(env)
        if flags_mutator:
            flags_mutator(flags)
        env.process(task_process(env, cpu, task, rng, metrics, flags, cfg))
        env.run(until=duration)
        return metrics, flags

    def test_no_deadline_misses_single_task_normal_load(self):
        task = make_task("Control-A", priority=1, period_ms=20, bcet_ms=3,
                         wcet=6, deadline_ms=20)
        metrics, _ = self._run_mini(task, duration=600.0)
        assert metrics.hard_deadline_misses == 0
        assert not metrics.safety_violation

    def test_hard_activations_approximately_correct(self):
        # period=20, exec_time≈4.5ms → inter-activation≈24.5ms → ~24 activations in 600ms
        task = make_task(period_ms=20, deadline_ms=20)
        metrics, _ = self._run_mini(task, duration=600.0)
        assert 18 <= metrics.hard_activations <= 32

    def test_cpu_utilisation_in_expected_range(self):
        # exec_time≈4.5ms, inter-activation≈24.5ms → utilisation≈0.18
        task = make_task(period_ms=20, wcet=6, deadline_ms=20)
        metrics, _ = self._run_mini(task, duration=600.0)
        u = metrics.cpu_utilisation(600.0)
        assert 0.10 <= u <= 0.40

    def test_suspended_flag_skips_hard_task(self):
        task = make_task(criticality="hard")

        def set_suspended(f): f.suspended = True

        metrics, _ = self._run_mini(task, duration=200.0,
                                    flags_mutator=set_suspended)
        # activations are recorded before the flag is checked
        assert metrics.hard_activations > 0
        # but no CPU time was consumed
        assert metrics.cpu_utilisation(200.0) == 0.0

    def test_block_new_activations_skips_hard_task(self):
        task = make_task(criticality="hard")

        def set_block(f): f.block_new_activations = True

        metrics, _ = self._run_mini(task, duration=200.0,
                                    flags_mutator=set_block)
        assert metrics.cpu_utilisation(200.0) == 0.0

    def test_soft_task_not_suppressed_by_suspended(self):
        task = make_task(criticality="soft", period_ms=50, deadline_ms=50,
                         wcet=5, bcet_ms=1)

        def set_suspended(f): f.suspended = True

        metrics, _ = self._run_mini(task, duration=600.0,
                                    flags_mutator=set_suspended)
        assert metrics.cpu_utilisation(600.0) > 0.0

    def test_active_task_count_returns_to_zero(self):
        task = make_task(period_ms=20, deadline_ms=20)
        metrics, flags = self._run_mini(task, duration=600.0)
        assert flags.active_task_count == 0

    def test_quiescence_event_triggered_when_block_set(self):
        # Use bcet=wcet=5 (deterministic) so first activation runs from t=20 to t=25.
        # Set block at t=22 (mid-execution) → event fires when task finishes at t=25.
        task = TaskSpec("Control-A", 1, 20, 5, 5, 5, 5, 20, "hard")
        cfg = make_cfg(tasks=[task], sim_duration_ms=200.0,
                       jitter_max_ms=0.0, ctx_switch_ms=0.0)
        env = simpy.Environment()
        cpu = simpy.PriorityResource(env, capacity=1)
        rng = np.random.default_rng(0)
        metrics = Metrics()
        flags   = SimFlags(env)

        def _set_block(env, flags):
            yield env.timeout(22.0)  # task is executing (t=20 to t=25)
            flags.block_new_activations = True

        env.process(task_process(env, cpu, task, rng, metrics, flags, cfg))
        env.process(_set_block(env, flags))
        env.run(until=200.0)

        assert flags.quiescence_event.triggered

    def test_deadline_miss_recorded_on_overloaded_task(self):
        # Force deadline miss: give only 1ms CPU budget for a 20ms-WCET task
        task = TaskSpec("T", 1, 20, 1, 18, 18, 18, 5, "hard")  # deadline=5ms, WCET=18ms
        cfg = make_cfg(load="normal", ctx_switch_ms=0.0, jitter_max_ms=0.0,
                       tasks=[task], sim_duration_ms=200.0)
        env = simpy.Environment()
        cpu = simpy.PriorityResource(env, capacity=1)
        rng = np.random.default_rng(0)
        metrics = Metrics()
        flags   = SimFlags(env)
        env.process(task_process(env, cpu, task, rng, metrics, flags, cfg))
        env.run(until=200.0)
        assert metrics.hard_deadline_misses > 0
        assert metrics.safety_violation


# ---------------------------------------------------------------------------
# run_simulation / _run_trial — integration
# ---------------------------------------------------------------------------

class TestRunSimulation:
    def test_returns_correct_number_of_results(self):
        cfg = make_cfg(n_trials=5, sim_duration_ms=200.0)
        rta = dummy_rta(cfg)
        results = run_simulation(cfg, rta)
        assert len(results) <= 5
        assert len(results) >= 1

    def test_sim_result_fields_populated(self):
        cfg = make_cfg(n_trials=1, sim_duration_ms=200.0)
        rta = dummy_rta(cfg)
        r = run_simulation(cfg, rta)[0]
        assert r.experiment_id == "TEST"
        assert r.trial == 0
        assert r.seed == 0
        assert isinstance(r.hard_deadline_misses, int)
        assert isinstance(r.cpu_utilisation, float)
        assert isinstance(r.safety_violation, bool)
        assert isinstance(r.update_aborted, bool)

    def test_different_trials_use_different_seeds(self):
        cfg = make_cfg(n_trials=5, sim_duration_ms=200.0)
        rta = dummy_rta(cfg)
        results = run_simulation(cfg, rta)
        seeds = [r.seed for r in results]
        assert len(set(seeds)) == len(seeds)  # all unique

    def test_no_deadline_misses_full_task_set_normal_load(self):
        # All 7 tasks (6 periodic + 1 background) at normal load, stub strategy
        cfg = make_cfg(strategy="quiescence", load="normal",
                       n_trials=3, sim_duration_ms=600.0)
        rta = dummy_rta(cfg)
        results = run_simulation(cfg, rta)
        for r in results:
            assert r.hard_deadline_misses == 0, (
                f"Trial {r.trial}: {r.hard_deadline_misses} hard misses at normal load"
            )

    def test_hard_activations_positive(self):
        cfg = make_cfg(n_trials=1, sim_duration_ms=600.0)
        rta = dummy_rta(cfg)
        r = run_simulation(cfg, rta)[0]
        assert r.hard_activations > 0

    def test_cpu_utilisation_reasonable_normal_load(self):
        # Normal-load utilisation should be ~30 % (from Section 3.4)
        cfg = make_cfg(load="normal", n_trials=3, sim_duration_ms=600.0)
        rta = dummy_rta(cfg)
        results = run_simulation(cfg, rta)
        for r in results:
            assert 0.15 <= r.cpu_utilisation <= 0.65

    def test_preemption_count_positive(self):
        cfg = make_cfg(n_trials=1, sim_duration_ms=600.0)
        rta = dummy_rta(cfg)
        r = run_simulation(cfg, rta)[0]
        assert r.preemption_count > 0


# ---------------------------------------------------------------------------
# _converged
# ---------------------------------------------------------------------------

class TestConverged:
    def _make_results(self, n, latency=10.0, misses=0, activations=30) -> list:
        from models import SimResult
        return [
            SimResult(
                experiment_id="T", trial=i, seed=i,
                latency_ms=latency + np.random.default_rng(i).normal(0, 0.01),
                unavailability_ms=0.0,
                hard_deadline_misses=misses,
                soft_deadline_misses=0,
                hard_activations=activations,
                safety_violation=misses > 0,
                update_aborted=False,
                cpu_utilisation=0.3,
                preemption_count=10,
            )
            for i in range(n)
        ]

    def test_too_few_results_not_converged(self):
        results = self._make_results(35)
        assert not _converged(results)

    def test_stable_results_converge(self):
        # std=0.01, mean=10 → relative precision = 0.003% << 2% threshold
        results = self._make_results(50, latency=10.0)
        assert _converged(results)

    def test_highly_variable_results_not_converged(self):
        # U(0, 1000): mean≈500, std≈288 → CI half-width≈79.8 ≈ 16% of mean >> 2%
        from models import SimResult
        rng = np.random.default_rng(0)
        results = [
            SimResult(
                experiment_id="T", trial=i, seed=i,
                latency_ms=float(rng.uniform(0.0, 1000.0)),
                unavailability_ms=0.0,
                hard_deadline_misses=0,
                soft_deadline_misses=0,
                hard_activations=30,
                safety_violation=False,
                update_aborted=False,
                cpu_utilisation=0.3,
                preemption_count=10,
            )
            for i in range(50)
        ]
        assert not _converged(results)


# ---------------------------------------------------------------------------
# Phase 4 — DSU strategy integration tests
# ---------------------------------------------------------------------------

class TestStrategyMetrics:
    """Integration tests: verify each DSU strategy records correct metrics."""

    def _det_task(self, priority=1, period_ms=20.0, exec_ms=5.0,
                  deadline_ms=20.0, criticality="hard") -> TaskSpec:
        """Deterministic task: bcet = wcet (all loads), no jitter."""
        return TaskSpec(
            name="Control-A", priority=priority, period_ms=period_ms,
            bcet_ms=exec_ms, wcet_normal=exec_ms,
            wcet_high=exec_ms, wcet_sat=exec_ms,
            deadline_ms=deadline_ms, criticality=criticality,
        )

    def _cfg(self, strategy, task, trigger_time_ms=50.0, update_wcet_ms=10.0,
             n_validate=3) -> ExperimentConfig:
        return ExperimentConfig(
            experiment_id="TEST", strategy=strategy, load="normal",
            n_trials=1, sim_duration_ms=200.0,
            trigger_time_ms=trigger_time_ms,
            update_wcet_ms=update_wcet_ms, n_validate=n_validate,
            patch_cost_ms=0.5, ctx_switch_ms=0.0, jitter_max_ms=0.0,
            css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
            tasks=[task],
        )

    def _run(self, cfg) -> "SimResult":
        from simulator import _run_trial
        return _run_trial(cfg, dummy_rta(cfg), seed=0)

    # ── Restart ──────────────────────────────────────────────────────────────

    def test_restart_latency_equals_update_wcet(self):
        cfg = self._cfg("restart", self._det_task(), trigger_time_ms=50.0,
                        update_wcet_ms=10.0)
        r = self._run(cfg)
        assert r.latency_ms == pytest.approx(10.0)

    def test_restart_unavailability_equals_update_wcet(self):
        cfg = self._cfg("restart", self._det_task(), update_wcet_ms=10.0)
        r = self._run(cfg)
        assert r.unavailability_ms == pytest.approx(10.0)

    def test_restart_no_deadline_misses_normal_load(self):
        cfg = make_cfg(strategy="restart", load="normal", n_trials=1,
                       sim_duration_ms=600.0, trigger_time_ms=50.0,
                       jitter_max_ms=0.0, ctx_switch_ms=0.0)
        r = _run_trial(cfg, dummy_rta(cfg), seed=0)
        assert r.hard_deadline_misses == 0
        assert not r.safety_violation
        assert not r.update_aborted

    # ── Quiescence ───────────────────────────────────────────────────────────

    def test_quiescence_unavailability_equals_update_wcet(self):
        # trigger between task activations → immediate quiescence
        # task: period=20ms, exec=5ms → activates at t=20 finishes at t=25
        # trigger at t=30 → no active tasks, quiescence immediate
        cfg = self._cfg("quiescence", self._det_task(exec_ms=5.0),
                        trigger_time_ms=30.0, update_wcet_ms=10.0)
        r = self._run(cfg)
        assert r.unavailability_ms == pytest.approx(10.0)

    def test_quiescence_latency_immediate_when_no_active_tasks(self):
        # trigger at t=30 (task finished at t=25) → quiescence_wait=0
        cfg = self._cfg("quiescence", self._det_task(exec_ms=5.0),
                        trigger_time_ms=30.0, update_wcet_ms=10.0)
        r = self._run(cfg)
        assert r.latency_ms == pytest.approx(10.0)

    def test_quiescence_latency_includes_wait_when_task_executing(self):
        # trigger at t=22 while task executes t=20→25; quiescence_wait=3ms
        cfg = self._cfg("quiescence", self._det_task(exec_ms=5.0),
                        trigger_time_ms=22.0, update_wcet_ms=10.0)
        r = self._run(cfg)
        assert r.latency_ms == pytest.approx(13.0)  # 3ms wait + 10ms update
        assert r.unavailability_ms == pytest.approx(10.0)

    def test_quiescence_no_deadline_misses_normal_load(self):
        cfg = make_cfg(strategy="quiescence", load="normal", n_trials=1,
                       sim_duration_ms=600.0, trigger_time_ms=22.0,
                       jitter_max_ms=0.0, ctx_switch_ms=0.0)
        r = _run_trial(cfg, dummy_rta(cfg), seed=0)
        assert r.hard_deadline_misses == 0
        assert not r.update_aborted

    # ── Live Patch ───────────────────────────────────────────────────────────

    def test_livepatch_zero_unavailability(self):
        cfg = self._cfg("livepatch", self._det_task())
        r = self._run(cfg)
        assert r.unavailability_ms == pytest.approx(0.0)

    def test_livepatch_latency_wait_plus_patch_cost(self):
        # trigger_time=50ms, period=20ms → next boundary=60ms, wait=10ms
        # latency = 10 + 0.5 = 10.5ms
        cfg = self._cfg("livepatch", self._det_task(period_ms=20.0),
                        trigger_time_ms=50.0)
        r = self._run(cfg)
        assert r.latency_ms == pytest.approx(10.5)

    def test_livepatch_no_deadline_misses_normal_load(self):
        cfg = make_cfg(strategy="livepatch", load="normal", n_trials=1,
                       sim_duration_ms=600.0, trigger_time_ms=50.0,
                       jitter_max_ms=0.0, ctx_switch_ms=0.0)
        r = _run_trial(cfg, dummy_rta(cfg), seed=0)
        assert r.hard_deadline_misses == 0
        assert not r.update_aborted

    # ── Versioned Execution ───────────────────────────────────────────────────

    def test_versioned_latency_is_n_validate_times_period(self):
        # n_validate=3, period=20ms → latency=60ms; shadow succeeds (exec=5ms)
        cfg = self._cfg("versioned", self._det_task(exec_ms=5.0),
                        trigger_time_ms=50.0, n_validate=3)
        r = self._run(cfg)
        assert r.latency_ms == pytest.approx(60.0)

    def test_versioned_zero_unavailability(self):
        cfg = self._cfg("versioned", self._det_task(exec_ms=5.0),
                        n_validate=3)
        r = self._run(cfg)
        assert r.unavailability_ms == pytest.approx(0.0)

    def test_versioned_no_abort_when_shadow_meets_deadline(self):
        cfg = self._cfg("versioned", self._det_task(exec_ms=5.0),
                        trigger_time_ms=50.0, n_validate=3)
        r = self._run(cfg)
        assert not r.update_aborted

    def test_versioned_abort_on_shadow_deadline_miss(self):
        # Shadow inherits the primary's deadline.  Set deadline < exec_time so
        # the shadow (exec=5ms, deadline=3ms) always misses on its first period.
        task = TaskSpec("Control-A", 1, 20, 5, 5, 5, 5, 3, "hard")
        cfg = ExperimentConfig(
            experiment_id="TEST", strategy="versioned", load="normal",
            n_trials=1, sim_duration_ms=200.0, trigger_time_ms=20.0,
            update_wcet_ms=10.0, n_validate=1, patch_cost_ms=0.5,
            ctx_switch_ms=0.0, jitter_max_ms=0.0,
            css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
            tasks=[task],
        )
        r = _run_trial(cfg, dummy_rta(cfg), seed=0)
        assert r.update_aborted is True
        assert r.unavailability_ms == pytest.approx(0.0)

    def test_versioned_no_deadline_misses_normal_load(self):
        cfg = make_cfg(strategy="versioned", load="normal", n_trials=1,
                       sim_duration_ms=600.0, trigger_time_ms=50.0,
                       jitter_max_ms=0.0, ctx_switch_ms=0.0)
        r = _run_trial(cfg, dummy_rta(cfg), seed=0)
        assert r.hard_deadline_misses == 0
        assert not r.update_aborted
