"""Unit tests for src/cross_layer.py."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cross_layer import (
    compute_divergence,
    fidelity_score,
    latency_deviation,
    utilization_deviation,
    write_cross_layer_json,
    METRIC_MAP,
)
from models import AggregateResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_agg(**overrides) -> AggregateResult:
    defaults = dict(
        experiment_id="TEST",
        strategy="restart",
        load="normal",
        n_trials=10,
        latency_mean=50.0,
        latency_std=5.0,
        latency_ci95=(45.0, 55.0),
        latency_p5=40.0,
        latency_p95=60.0,
        unavail_mean=100.0,
        unavail_ci95=(90.0, 110.0),
        miss_rate_mean=0.02,
        miss_rate_ci95=(0.01, 0.03),
        css_score=0.3,
        rta_predicted_unsafe=False,
        sim_observed_unsafe=False,
    )
    defaults.update(overrides)
    return AggregateResult(**defaults)


def make_exec_agg(**overrides) -> dict:
    defaults = dict(
        experiment_id="TEST",
        strategy="restart",
        workload="http",
        n_trials=10,
        update_latency_mean_ms=50.0,
        downtime_mean_ms=100.0,
        cpu_utilization_mean=0.3,
        context_switches_mean=500.0,
        timeout_rate=0.02,
        aborted_rate=0.0,
        throughput_mean=200.0,
        response_latency_mean_ms=10.0,
    )
    defaults.update(overrides)
    return defaults


# ---------------------------------------------------------------------------
# fidelity_score
# ---------------------------------------------------------------------------

class TestFidelityScore:
    def test_perfect_agreement(self):
        assert fidelity_score([0.0, 0.0, 0.0]) == pytest.approx(1.0)

    def test_complete_divergence(self):
        assert fidelity_score([1.0, 1.0, 1.0]) == pytest.approx(0.0)

    def test_partial_agreement(self):
        score = fidelity_score([0.0, 0.5, 1.0])
        assert score == pytest.approx(1 - (0.0 + 0.5 + 1.0) / 3)

    def test_empty_returns_one(self):
        assert fidelity_score([]) == pytest.approx(1.0)

    def test_clamped_deviations_produce_valid_score(self):
        # Each deviation is already clamped to [0,1] by compute_divergence
        score = fidelity_score([0.2, 0.4, 0.1])
        assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# latency_deviation / utilization_deviation
# ---------------------------------------------------------------------------

class TestDeviationHelpers:
    def test_identical_latency_zero_deviation(self):
        assert latency_deviation(50.0, 50.0) == pytest.approx(0.0)

    def test_double_latency(self):
        assert latency_deviation(50.0, 100.0) == pytest.approx(1.0)

    def test_half_latency(self):
        assert latency_deviation(100.0, 50.0) == pytest.approx(0.5)

    def test_zero_sim_latency_no_division_error(self):
        dev = latency_deviation(0.0, 10.0)
        assert dev >= 0.0

    def test_utilization_deviation_symmetric(self):
        assert utilization_deviation(0.6, 0.3) == pytest.approx(
            utilization_deviation(0.3, 0.6) * (0.3 / 0.6)
            # Note: formula is abs-difference / sim, so not symmetric
        )

    def test_identical_utilization_zero_deviation(self):
        assert utilization_deviation(0.5, 0.5) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# compute_divergence
# ---------------------------------------------------------------------------

class TestComputeDivergence:
    def test_perfect_match_fidelity_one(self):
        agg = make_agg(
            latency_mean=50.0,
            unavail_mean=100.0,
            miss_rate_mean=0.02,
        )
        exec_agg = make_exec_agg(
            update_latency_mean_ms=50.0,
            downtime_mean_ms=100.0,
            timeout_rate=0.02,
            cpu_utilization_mean=0.0,
            context_switches_mean=0.0,
        )
        sim_extra = {"cpu_utilisation": 0.0, "preemption_count": 0.0}
        result = compute_divergence(agg, exec_agg, sim_extra)
        assert result["fidelity"] == pytest.approx(1.0)

    def test_returns_all_metric_map_fields(self):
        agg = make_agg()
        result = compute_divergence(agg, make_exec_agg())
        metric_names = {m["sim_field"] for m in result["metrics"]}
        expected = {sim_f for sim_f, _, _ in METRIC_MAP}
        assert metric_names == expected

    def test_fidelity_within_range(self):
        agg = make_agg(latency_mean=50.0, unavail_mean=100.0, miss_rate_mean=0.1)
        exec_agg = make_exec_agg(
            update_latency_mean_ms=200.0,  # large deviation
            downtime_mean_ms=0.0,
            timeout_rate=0.0,
        )
        result = compute_divergence(agg, exec_agg)
        assert 0.0 <= result["fidelity"] <= 1.0

    def test_deviations_clamped_to_one(self):
        agg = make_agg(latency_mean=1.0)
        exec_agg = make_exec_agg(update_latency_mean_ms=1_000_000.0)
        result = compute_divergence(agg, exec_agg)
        for m in result["metrics"]:
            assert m["clamped"] <= 1.0

    def test_schedulability_error_false_when_both_safe(self):
        agg = make_agg(rta_predicted_unsafe=False, sim_observed_unsafe=False)
        exec_agg = make_exec_agg(aborted_rate=0.0)
        result = compute_divergence(agg, exec_agg)
        assert result["schedulability_error"] is False

    def test_schedulability_error_true_when_mismatch(self):
        # RTA says safe (predicted_unsafe=False), but execution aborted > 50%
        agg = make_agg(rta_predicted_unsafe=False)
        exec_agg = make_exec_agg(aborted_rate=0.8)
        result = compute_divergence(agg, exec_agg)
        assert result["schedulability_error"] is True

    def test_missing_exec_fields_default_to_zero(self):
        agg = make_agg()
        result = compute_divergence(agg, {})
        assert isinstance(result["fidelity"], float)


# ---------------------------------------------------------------------------
# write_cross_layer_json
# ---------------------------------------------------------------------------

class TestWriteCrossLayerJson:
    def test_output_contains_three_top_level_keys(self, tmp_path):
        agg = make_agg()
        exec_agg = make_exec_agg()
        div = compute_divergence(agg, exec_agg)
        out = tmp_path / "cross_layer.json"
        write_cross_layer_json(out, agg, exec_agg, div)
        data = json.loads(out.read_text())
        assert set(data.keys()) == {"simulation", "execution", "divergence"}

    def test_simulation_section_has_strategy(self, tmp_path):
        agg = make_agg(strategy="quiescence")
        out = tmp_path / "cl.json"
        write_cross_layer_json(out, agg, make_exec_agg(), compute_divergence(agg, make_exec_agg()))
        data = json.loads(out.read_text())
        assert data["simulation"]["strategy"] == "quiescence"

    def test_fidelity_preserved_in_output(self, tmp_path):
        agg = make_agg()
        exec_agg = make_exec_agg()
        div = compute_divergence(agg, exec_agg)
        out = tmp_path / "cl.json"
        write_cross_layer_json(out, agg, exec_agg, div)
        data = json.loads(out.read_text())
        assert "fidelity" in data["divergence"]
        assert 0.0 <= data["divergence"]["fidelity"] <= 1.0
