from pathlib import Path
import sys
import pytest

pytest.importorskip("simpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from run_paired_experiment import _comparable_config


def test_comparable_config_excludes_only_arm_identifiers_and_execution():
    from dataclasses import dataclass
    @dataclass
    class Config:
        strategy: str
        experiment_id: str
        load: str
        execution: object = None
    assert _comparable_config(Config("none", "B", "normal")) == _comparable_config(
        Config("restart", "T", "normal", {"enabled": True})
    )
