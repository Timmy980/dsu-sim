"""Unit tests for execution block config parsing."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from run_experiment import _parse_and_validate, _parse_execution_config
from models import ExperimentConfig, ExecutionConfig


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
# No execution block → execution is None
# ---------------------------------------------------------------------------

def test_no_execution_block_gives_none():
    cfg = parse(minimal_raw())
    assert cfg.execution is None


def test_execution_disabled_gives_none():
    cfg = parse(minimal_raw(execution={"enabled": False}))
    assert cfg.execution is None


def test_execution_empty_block_gives_none():
    cfg = parse(minimal_raw(execution={}))
    assert cfg.execution is None


# ---------------------------------------------------------------------------
# Enabled execution block → ExecutionConfig populated
# ---------------------------------------------------------------------------

def test_execution_enabled_returns_config():
    raw = minimal_raw(execution={"enabled": True})
    cfg = parse(raw)
    assert cfg.execution is not None
    assert isinstance(cfg.execution, ExecutionConfig)
    assert cfg.execution.enabled is True


def test_execution_defaults():
    raw = minimal_raw(execution={"enabled": True})
    cfg = parse(raw)
    ec = cfg.execution
    assert ec.isolation == "native"
    assert ec.duration_sec == 120
    assert ec.workload_type == "synthetic"
    assert ec.trials == 30
    assert ec.sample_interval_ms == 100
    assert ec.collect_perf is False
    assert ec.warmup_sec == 10


def test_execution_full_block():
    raw = minimal_raw(execution={
        "enabled": True,
        "isolation": "docker",
        "duration_sec": 60,
        "trials": 5,
        "warmup_sec": 3,
        "system": {
            "launch_script": "./scripts/launch.sh",
            "baseline_path": "./systems/baseline/",
            "updated_path":  "./systems/updated/",
        },
        "workload": {
            "type": "http",
            "generator": "./workloads/http/load_test.py",
            "request_rate": 500,
            "concurrency": 50,
            "seed": 42,
        },
        "update": {
            "trigger_after_sec": 30,
            "apply_script": "./scripts/apply_patch.sh",
        },
        "monitoring": {
            "sample_interval_ms": 200,
            "collect_perf": True,
        },
    })
    cfg = parse(raw)
    ec = cfg.execution
    assert ec.isolation == "docker"
    assert ec.duration_sec == 60
    assert ec.trials == 5
    assert ec.warmup_sec == 3
    assert ec.launch_script == "./scripts/launch.sh"
    assert ec.baseline_path == "./systems/baseline/"
    assert ec.updated_path  == "./systems/updated/"
    assert ec.workload_type == "http"
    assert ec.request_rate == 500
    assert ec.concurrency == 50
    assert ec.seed == 42
    assert ec.trigger_after_sec == 30
    assert ec.apply_script == "./scripts/apply_patch.sh"
    assert ec.sample_interval_ms == 200
    assert ec.collect_perf is True


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------

def test_invalid_isolation_adds_error():
    errors: list[str] = []
    result = _parse_execution_config(
        {"enabled": True, "isolation": "qemu"},
        errors,
    )
    # Should still return an ExecutionConfig (best-effort) but record the error
    assert any("isolation" in e for e in errors)


def test_invalid_workload_type_adds_error():
    errors: list[str] = []
    _parse_execution_config(
        {"enabled": True, "workload": {"type": "quantum"}},
        errors,
    )
    assert any("workload" in e.lower() for e in errors)


# ---------------------------------------------------------------------------
# Backward-compatibility: existing tests are not broken
# ---------------------------------------------------------------------------

def test_existing_config_fields_unchanged():
    cfg = parse(minimal_raw())
    assert cfg.experiment_id == "TEST01"
    assert cfg.strategy == "restart"
    assert cfg.load == "normal"
    assert cfg.n_trials == 10
    assert len(cfg.tasks) == 1
