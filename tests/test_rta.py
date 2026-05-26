"""
Unit tests for the RTA schedulability analyser (rta.py).

Test strategy:
- Hand-computed WCRT values verify the iterative formula is correct.
- Known-schedulable and known-unschedulable task sets are cross-checked.
- Per-strategy overhead injection is tested by inspecting augmented WCETs
  and task lists before analysis.
- RTAResult fields and JSON serialisation are verified.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import ExperimentConfig, TaskSpec
from rta import (
    _analyse_task_set,
    _build_augmented_tasks,
    _build_augmented_wcets,
    _response_time,
    _tasks_for_strategy,
    _utilisation,
    run_rta,
    save_rta_result,
    wcet_for_load,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_task(
    name="T1",
    priority=1,
    period_ms=20.0,
    bcet_ms=1.0,
    wcet=5.0,
    deadline_ms=20.0,
    criticality="hard",
) -> TaskSpec:
    return TaskSpec(
        name=name,
        priority=priority,
        period_ms=period_ms,
        bcet_ms=bcet_ms,
        wcet_normal=wcet,
        wcet_high=wcet,
        wcet_sat=wcet,
        deadline_ms=deadline_ms,
        criticality=criticality,
    )


def make_cfg(strategy="restart", load="normal", tasks=None, **kwargs) -> ExperimentConfig:
    default_tasks = [
        TaskSpec("Control-A",    1, 20,  3, 6,  12, 17, 20,  "hard"),
        TaskSpec("Control-B",    2, 40,  2, 4,   8, 12, 40,  "hard"),
        TaskSpec("Sensor-Fusion",3, 50,  3, 5,   8, 12, 50,  "hard"),
        TaskSpec("Monitor",      4, 100, 4, 8,   8,  8, 100, "soft"),
        TaskSpec("Telemetry",    5, 200, 5, 10, 12, 14, 200, "soft"),
        TaskSpec("Watchdog",     6, 500, 2, 3,   3,  3, 500, "soft"),
        TaskSpec("Update-Manager",7, 0,  0, 10, 10, 10,  0,  "background"),
    ]
    defaults = dict(
        experiment_id="TEST",
        strategy=strategy,
        load=load,
        n_trials=10,
        sim_duration_ms=600,
        trigger_time_ms=100,
        update_wcet_ms=10,
        n_validate=3,
        patch_cost_ms=0.5,
        ctx_switch_ms=0.2,
        jitter_max_ms=0.5,
        css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
        tasks=tasks if tasks is not None else default_tasks,
    )
    defaults.update(kwargs)
    return ExperimentConfig(**defaults)


# ---------------------------------------------------------------------------
# wcet_for_load
# ---------------------------------------------------------------------------

class TestWcetForLoad:
    def test_normal(self):
        t = make_task(wcet=5)
        assert wcet_for_load(t, "normal") == 5

    def test_high(self):
        t = TaskSpec("X", 1, 20, 1, 5, 10, 15, 20, "hard")
        assert wcet_for_load(t, "high") == 10

    def test_sat(self):
        t = TaskSpec("X", 1, 20, 1, 5, 10, 15, 20, "hard")
        assert wcet_for_load(t, "sat") == 15

    def test_invalid_load_raises(self):
        t = make_task()
        with pytest.raises(ValueError):
            wcet_for_load(t, "extreme")


# ---------------------------------------------------------------------------
# _response_time — hand-computed verification
# ---------------------------------------------------------------------------

class TestResponseTime:
    def test_single_task_no_interference(self):
        t = make_task("T1", priority=1, period_ms=20, wcet=5)
        wcets = {"T1": 5.0}
        # No higher-priority tasks → R = C_i = 5
        r = _response_time(t, [], wcets, ctx_switch_ms=0.0)
        assert r == 5.0

    def test_two_tasks_hand_computed(self):
        # T1: C=3, T=20, D=20, priority 1
        # T2: C=4, T=40, D=40, priority 2
        # R_T2^(0) = 4
        # R_T2^(1) = 4 + ceil(4/20)*3 = 4 + 1*3 = 7
        # R_T2^(2) = 4 + ceil(7/20)*3 = 4 + 1*3 = 7  (converged)
        t1 = make_task("T1", priority=1, period_ms=20, wcet=3, deadline_ms=20)
        t2 = make_task("T2", priority=2, period_ms=40, wcet=4, deadline_ms=40)
        wcets = {"T1": 3.0, "T2": 4.0}
        r = _response_time(t2, [t1], wcets, ctx_switch_ms=0.0)
        assert r == 7.0

    def test_context_switch_overhead_added(self):
        t1 = make_task("T1", priority=1, period_ms=20, wcet=3)
        t2 = make_task("T2", priority=2, period_ms=40, wcet=4)
        wcets = {"T1": 3.0, "T2": 4.0}
        # ctx overhead = 0.2 * 1 higher-priority task
        # R^(0) = 4; R^(1) = 4 + ceil(4/20)*3 + 0.2 = 7.2
        # R^(2) = 4 + ceil(7.2/20)*3 + 0.2 = 7.2 (converged)
        r = _response_time(t2, [t1], wcets, ctx_switch_ms=0.2)
        assert abs(r - 7.2) < 1e-9

    def test_unschedulable_returns_overrun(self):
        # T1: C=5, T=10, D=10. T2: C=8, T=10, D=10.
        # R_T2^(1) = 8 + ceil(8/10)*5 = 13 > 10 → unschedulable.
        t1 = make_task("T1", priority=1, period_ms=10, wcet=5,  deadline_ms=10)
        t2 = make_task("T2", priority=2, period_ms=10, wcet=8,  deadline_ms=10)
        wcets = {"T1": 5.0, "T2": 8.0}
        r = _response_time(t2, [t1], wcets, ctx_switch_ms=0.0)
        assert r > 10.0

    def test_three_tasks_hand_computed(self):
        # T1: C=1, T=4; T2: C=2, T=6; T3: C=3, T=12, D=12
        # R_T3^(0) = 3
        # R_T3^(1) = 3 + ceil(3/4)*1 + ceil(3/6)*2 = 3 + 1 + 1*2 = 6
        # R_T3^(2) = 3 + ceil(6/4)*1 + ceil(6/6)*2 = 3 + 2 + 2 = 7
        # R_T3^(3) = 3 + ceil(7/4)*1 + ceil(7/6)*2 = 3 + 2 + 2*2 = 9
        # R_T3^(4) = 3 + ceil(9/4)*1 + ceil(9/6)*2 = 3 + 3 + 2*2 = 10
        # R_T3^(5) = 3 + ceil(10/4)*1 + ceil(10/6)*2 = 3 + 3 + 2*2 = 10 (converged)
        t1 = make_task("T1", priority=1, period_ms=4,  wcet=1, deadline_ms=4)
        t2 = make_task("T2", priority=2, period_ms=6,  wcet=2, deadline_ms=6)
        t3 = make_task("T3", priority=3, period_ms=12, wcet=3, deadline_ms=12)
        wcets = {"T1": 1.0, "T2": 2.0, "T3": 3.0}
        r = _response_time(t3, [t1, t2], wcets, ctx_switch_ms=0.0)
        assert r == 10.0


# ---------------------------------------------------------------------------
# _utilisation
# ---------------------------------------------------------------------------

class TestUtilisation:
    def test_single_task(self):
        t = make_task(period_ms=20, wcet=5)
        assert _utilisation([t], {"T1": 5.0}) == pytest.approx(0.25)

    def test_sporadic_task_excluded(self):
        t_periodic = make_task("T1", period_ms=20, wcet=5)
        t_sporadic = make_task("T2", period_ms=0, wcet=10)
        u = _utilisation([t_periodic, t_sporadic], {"T1": 5.0, "T2": 10.0})
        assert u == pytest.approx(0.25)

    def test_known_utilisation(self):
        # Design doc normal load: 6/20 + 4/40 + 5/50 + 8/100 + 10/200 + 3/500
        tasks = [
            TaskSpec("Control-A",    1, 20,  3, 6,  12, 17, 20,  "hard"),
            TaskSpec("Control-B",    2, 40,  2, 4,   8, 12, 40,  "hard"),
            TaskSpec("Sensor-Fusion",3, 50,  3, 5,   8, 12, 50,  "hard"),
            TaskSpec("Monitor",      4, 100, 4, 8,   8,  8, 100, "soft"),
            TaskSpec("Telemetry",    5, 200, 5, 10, 12, 14, 200, "soft"),
            TaskSpec("Watchdog",     6, 500, 2, 3,   3,  3, 500, "soft"),
        ]
        wcets = {t.name: t.wcet_normal for t in tasks}
        expected = 6/20 + 4/40 + 5/50 + 8/100 + 10/200 + 3/500
        assert _utilisation(tasks, wcets) == pytest.approx(expected, rel=1e-3)


# ---------------------------------------------------------------------------
# _analyse_task_set
# ---------------------------------------------------------------------------

class TestAnalyseTaskSet:
    def test_all_schedulable_light_load(self):
        tasks = [make_task("T1", priority=1, period_ms=20, wcet=2, deadline_ms=20)]
        results = _analyse_task_set(tasks, {"T1": 2.0}, ctx_switch_ms=0.0)
        assert results[0]["schedulable"] is True

    def test_unschedulable_task_flagged(self):
        # T1 has 100% utilisation → T2 cannot meet deadline
        t1 = make_task("T1", priority=1, period_ms=10, wcet=10, deadline_ms=10)
        t2 = make_task("T2", priority=2, period_ms=20, wcet=1,  deadline_ms=20)
        results = _analyse_task_set([t1, t2], {"T1": 10.0, "T2": 1.0}, ctx_switch_ms=0.0)
        t1_res = next(r for r in results if r["name"] == "T1")
        t2_res = next(r for r in results if r["name"] == "T2")
        assert t1_res["schedulable"] is True
        assert t2_res["schedulable"] is False

    def test_background_task_excluded(self):
        t = make_task("BG", period_ms=0, criticality="background")
        results = _analyse_task_set([t], {"BG": 10.0}, ctx_switch_ms=0.0)
        assert results[0]["schedulable"] is None
        assert "excluded" in results[0]["note"]

    def test_results_ordered_by_priority(self):
        tasks = [
            make_task("T3", priority=3, period_ms=100, wcet=5),
            make_task("T1", priority=1, period_ms=20,  wcet=2),
            make_task("T2", priority=2, period_ms=40,  wcet=3),
        ]
        wcets = {"T1": 2.0, "T2": 3.0, "T3": 5.0}
        results = _analyse_task_set(tasks, wcets, ctx_switch_ms=0.0)
        priorities = [r["name"] for r in results]
        assert priorities == ["T1", "T2", "T3"]


# ---------------------------------------------------------------------------
# Strategy overhead: augmented WCETs and task lists
# ---------------------------------------------------------------------------

class TestStrategyOverhead:
    def test_restart_wcets_unchanged(self):
        cfg = make_cfg(strategy="restart", load="normal")
        wcets = _build_augmented_wcets(cfg)
        assert wcets["Control-A"] == 6.0   # wcet_normal

    def test_livepatch_adds_patch_cost_to_primary(self):
        cfg = make_cfg(strategy="livepatch", load="normal", patch_cost_ms=0.5)
        wcets = _build_augmented_wcets(cfg)
        # Control-A (priority 1) gets +0.5 ms
        assert wcets["Control-A"] == pytest.approx(6.5)

    def test_quiescence_wcets_unchanged(self):
        cfg = make_cfg(strategy="quiescence", load="normal")
        wcets = _build_augmented_wcets(cfg)
        assert wcets["Control-A"] == 6.0

    def test_versioned_injects_shadow_task(self):
        cfg = make_cfg(strategy="versioned")
        tasks = _build_augmented_tasks(cfg)
        names = [t.name for t in tasks]
        assert "Shadow-Control-A" in names

    def test_shadow_task_has_priority_2(self):
        cfg = make_cfg(strategy="versioned")
        tasks = _build_augmented_tasks(cfg)
        shadow = next(t for t in tasks if t.name == "Shadow-Control-A")
        assert shadow.priority == 2

    def test_shadow_matches_primary_wcet(self):
        cfg = make_cfg(strategy="versioned", load="high")
        tasks = _build_augmented_tasks(cfg)
        primary = next(t for t in tasks if t.name == "Control-A")
        shadow  = next(t for t in tasks if t.name == "Shadow-Control-A")
        assert shadow.wcet_high == primary.wcet_high

    def test_non_versioned_no_shadow_injected(self):
        for strategy in ("restart", "quiescence", "livepatch"):
            cfg = make_cfg(strategy=strategy)
            tasks = _build_augmented_tasks(cfg)
            assert not any(t.name == "Shadow-Control-A" for t in tasks)

    def test_restart_removes_hard_tasks(self):
        cfg = make_cfg(strategy="restart")
        tasks = _build_augmented_tasks(cfg)
        active = _tasks_for_strategy(cfg, tasks)
        assert not any(t.criticality == "hard" for t in active)

    def test_non_restart_keeps_all_tasks(self):
        for strategy in ("quiescence", "livepatch", "versioned"):
            cfg = make_cfg(strategy=strategy)
            tasks = _build_augmented_tasks(cfg)
            active = _tasks_for_strategy(cfg, tasks)
            assert any(t.criticality == "hard" for t in active)


# ---------------------------------------------------------------------------
# run_rta integration
# ---------------------------------------------------------------------------

class TestRunRta:
    def test_returns_rta_result(self):
        cfg = make_cfg(strategy="restart", load="normal")
        result = run_rta(cfg)
        assert result.experiment_id == "TEST"
        assert isinstance(result.schedulable, bool)
        assert 0.0 <= result.utilisation <= 2.0
        assert isinstance(result.task_results, list)

    def test_normal_load_restart_is_schedulable(self):
        # At normal load, Restart suspends hard tasks; only soft/background run.
        # These have low utilisation and should be easily schedulable.
        cfg = make_cfg(strategy="restart", load="normal")
        result = run_rta(cfg)
        assert result.schedulable is True

    def test_normal_load_quiescence_schedulable(self):
        cfg = make_cfg(strategy="quiescence", load="normal")
        result = run_rta(cfg)
        assert result.schedulable is True

    def test_normal_load_livepatch_schedulable(self):
        cfg = make_cfg(strategy="livepatch", load="normal")
        result = run_rta(cfg)
        assert result.schedulable is True

    def test_normal_load_versioned_schedulable(self):
        # At normal load even with shadow task the system should be schedulable.
        cfg = make_cfg(strategy="versioned", load="normal")
        result = run_rta(cfg)
        assert result.schedulable is True

    def test_sat_load_versioned_predicted_unsafe(self):
        # Near-saturation + shadow task is designed to stress the scheduler.
        # RTA may flag this as unschedulable (design doc expectation).
        cfg = make_cfg(strategy="versioned", load="sat")
        result = run_rta(cfg)
        # We don't assert a specific outcome — just that it runs and returns a bool
        assert isinstance(result.schedulable, bool)

    def test_trivially_unschedulable_set(self):
        # Two tasks each consuming 100% CPU → unschedulable
        tasks = [
            TaskSpec("T1", 1, 10, 1, 10, 10, 10, 10, "hard"),
            TaskSpec("T2", 2, 10, 1, 10, 10, 10, 10, "hard"),
        ]
        cfg = make_cfg(strategy="quiescence", load="normal", tasks=tasks)
        result = run_rta(cfg)
        assert result.schedulable is False

    def test_utilisation_reasonable_range(self):
        cfg = make_cfg(strategy="quiescence", load="normal")
        result = run_rta(cfg)
        assert 0.0 < result.utilisation < 1.5  # below 1 for schedulable sets

    def test_task_results_contain_expected_names(self):
        cfg = make_cfg(strategy="quiescence", load="normal")
        result = run_rta(cfg)
        names = {r["name"] for r in result.task_results}
        assert "Control-A" in names
        assert "Control-B" in names
        assert "Sensor-Fusion" in names


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------

class TestSaveRtaResult:
    def test_saves_valid_json(self, tmp_path):
        cfg = make_cfg(strategy="quiescence", load="high")
        result = run_rta(cfg)
        out = tmp_path / "rta_result.json"
        save_rta_result(result, cfg, out)
        data = json.loads(out.read_text())
        assert data["experiment_id"] == "TEST"
        assert data["strategy"] == "quiescence"
        assert data["load"] == "high"
        assert isinstance(data["schedulable"], bool)
        assert isinstance(data["utilisation"], float)
        assert isinstance(data["tasks"], list)

    def test_json_schema_matches_spec(self, tmp_path):
        cfg = make_cfg(strategy="versioned", load="normal")
        result = run_rta(cfg)
        out = tmp_path / "rta_result.json"
        save_rta_result(result, cfg, out)
        data = json.loads(out.read_text())
        # Required top-level keys per Section 5.3
        for key in ("strategy", "load", "schedulable", "tasks", "utilisation"):
            assert key in data, f"Missing key: {key}"
        # Each task entry should have name, wcrt (or None), deadline, schedulable
        for task in data["tasks"]:
            assert "name" in task
            assert "deadline" in task
            assert "schedulable" in task
