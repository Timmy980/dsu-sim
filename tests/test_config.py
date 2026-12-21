"""Unit tests for YAML config loading and validation (run_experiment.py)."""
import sys
from pathlib import Path

import pytest
import yaml

# Allow importing from src/ without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from run_experiment import load_config, _parse_and_validate
from models import ExperimentConfig, TaskSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MINIMAL_TASK = {
    "name": "Control-A",
    "priority": 1,
    "period_ms": 20,
    "bcet_ms": 3,
    "wcet_normal": 6,
    "wcet_high": 12,
    "wcet_sat": 17,
    "deadline_ms": 20,
    "criticality": "hard",
}

def minimal_raw(**overrides) -> dict:
    base = {
        "experiment_id": "TEST01",
        "strategy": "restart",
        "load": "normal",
        "n_trials": 10,
        "sim_duration_ms": 600,
        "trigger_time_ms": 100,
        "tasks": [MINIMAL_TASK.copy()],
    }
    base.update(overrides)
    return base


def parse(raw: dict) -> ExperimentConfig:
    return _parse_and_validate(raw, Path("test"))


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

class TestValidConfig:
    def test_parses_default_yaml(self, tmp_path):
        src = Path(__file__).parent.parent / "config" / "default.yaml"
        cfg = load_config(src)
        assert cfg.experiment_id == "E01"
        assert cfg.strategy == "restart"
        assert cfg.load == "normal"
        assert cfg.n_trials == 50
        assert len(cfg.tasks) == 7

    def test_all_fields_populated(self):
        cfg = parse(minimal_raw())
        assert cfg.experiment_id == "TEST01"
        assert cfg.strategy == "restart"
        assert cfg.load == "normal"
        assert cfg.n_trials == 10
        assert cfg.sim_duration_ms == 600.0
        assert cfg.trigger_time_ms == 100.0

    def test_default_update_fields(self):
        cfg = parse(minimal_raw())
        assert cfg.update_wcet_ms == 10
        assert cfg.n_validate == 3
        assert cfg.patch_cost_ms == 0.5

    def test_default_scheduler_fields(self):
        cfg = parse(minimal_raw())
        assert cfg.ctx_switch_ms == 0.2
        assert cfg.jitter_max_ms == 0.5

    def test_default_css_weights_sum_to_one(self):
        cfg = parse(minimal_raw())
        assert abs(sum(cfg.css_weights.values()) - 1.0) < 1e-6

    def test_explicit_update_block(self):
        raw = minimal_raw()
        raw["update"] = {"wcet_ms": 15, "n_validate": 5, "patch_cost_ms": 1.0}
        cfg = parse(raw)
        assert cfg.update_wcet_ms == 15
        assert cfg.n_validate == 5
        assert cfg.patch_cost_ms == 1.0

    def test_all_four_strategies_accepted(self):
        for strategy in ("restart", "quiescence", "livepatch", "versioned"):
            cfg = parse(minimal_raw(strategy=strategy))
            assert cfg.strategy == strategy

    def test_all_three_loads_accepted(self):
        for load in ("normal", "high", "sat"):
            cfg = parse(minimal_raw(load=load))
            assert cfg.load == load

    def test_task_parsed_correctly(self):
        cfg = parse(minimal_raw())
        t = cfg.tasks[0]
        assert isinstance(t, TaskSpec)
        assert t.name == "Control-A"
        assert t.priority == 1
        assert t.period_ms == 20.0
        assert t.bcet_ms == 3.0
        assert t.wcet_normal == 6.0
        assert t.wcet_high == 12.0
        assert t.wcet_sat == 17.0
        assert t.deadline_ms == 20.0
        assert t.criticality == "hard"

    def test_all_criticalities_accepted(self):
        for crit in ("hard", "soft", "background"):
            task = {**MINIMAL_TASK, "criticality": crit}
            cfg = parse(minimal_raw(tasks=[task]))
            assert cfg.tasks[0].criticality == crit

    def test_sporadic_task_zero_period(self):
        task = {**MINIMAL_TASK, "period_ms": 0, "deadline_ms": 0, "criticality": "background"}
        cfg = parse(minimal_raw(tasks=[task]))
        assert cfg.tasks[0].period_ms == 0.0


# ---------------------------------------------------------------------------
# Validation error tests
# ---------------------------------------------------------------------------

class TestValidationErrors:
    def _assert_error(self, raw: dict, fragment: str):
        with pytest.raises(ValueError, match=fragment):
            parse(raw)

    def test_missing_experiment_id(self):
        raw = minimal_raw()
        del raw["experiment_id"]
        self._assert_error(raw, "experiment_id")

    def test_missing_strategy(self):
        raw = minimal_raw()
        del raw["strategy"]
        self._assert_error(raw, "strategy")

    def test_missing_load(self):
        raw = minimal_raw()
        del raw["load"]
        self._assert_error(raw, "load")

    def test_missing_n_trials(self):
        raw = minimal_raw()
        del raw["n_trials"]
        self._assert_error(raw, "n_trials")

    def test_invalid_strategy(self):
        self._assert_error(minimal_raw(strategy="hot_reload"), "hot_reload")

    def test_invalid_load(self):
        self._assert_error(minimal_raw(load="extreme"), "extreme")

    def test_n_trials_zero(self):
        self._assert_error(minimal_raw(n_trials=0), "n_trials")

    def test_n_trials_negative(self):
        self._assert_error(minimal_raw(n_trials=-5), "n_trials")

    def test_sim_duration_zero(self):
        self._assert_error(minimal_raw(sim_duration_ms=0), "sim_duration_ms")

    def test_trigger_time_negative(self):
        self._assert_error(minimal_raw(trigger_time_ms=-1), "trigger_time_ms")

    def test_css_weights_dont_sum_to_one(self):
        raw = minimal_raw()
        raw["css_weights"] = {"deadline": 0.5, "unavailability": 0.5, "latency_variance": 0.5}
        self._assert_error(raw, "css_weights")

    def test_missing_tasks(self):
        raw = minimal_raw()
        del raw["tasks"]
        self._assert_error(raw, "tasks")

    def test_task_missing_priority(self):
        task = {k: v for k, v in MINIMAL_TASK.items() if k != "priority"}
        self._assert_error(minimal_raw(tasks=[task]), "priority")

    def test_task_missing_criticality(self):
        task = {k: v for k, v in MINIMAL_TASK.items() if k != "criticality"}
        self._assert_error(minimal_raw(tasks=[task]), "criticality")

    def test_task_invalid_criticality(self):
        task = {**MINIMAL_TASK, "criticality": "critical"}
        self._assert_error(minimal_raw(tasks=[task]), "critical")

    def test_task_wcet_below_bcet(self):
        task = {**MINIMAL_TASK, "wcet_normal": 1}  # bcet_ms = 3
        self._assert_error(minimal_raw(tasks=[task]), "wcet_normal")

    def test_task_priority_zero(self):
        task = {**MINIMAL_TASK, "priority": 0}
        self._assert_error(minimal_raw(tasks=[task]), "priority")

    def test_task_negative_bcet(self):
        task = {**MINIMAL_TASK, "bcet_ms": -1}
        self._assert_error(minimal_raw(tasks=[task]), "bcet_ms")


# ---------------------------------------------------------------------------
# load_config file I/O test
# ---------------------------------------------------------------------------

class TestLoadConfigFile:
    def test_reads_yaml_file(self, tmp_path):
        raw = minimal_raw()
        p = tmp_path / "test.yaml"
        p.write_text(yaml.dump(raw))
        cfg = load_config(p)
        assert cfg.experiment_id == "TEST01"

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.yaml")


def test_no_update_is_a_valid_counterfactual_strategy():
    from run_experiment import VALID_STRATEGIES

    assert "none" in VALID_STRATEGIES
