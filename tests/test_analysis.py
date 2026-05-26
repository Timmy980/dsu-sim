"""
Unit tests for the statistical analyser (analysis.py — Phase 5).

Coverage:
- aggregate_trials: all fields, miss-rate calculation, CI formula
- compute_css_scores: normalisation, weights, single-config edge case
- css_sensitivity: four variants returned
- rta_confusion_matrix: all four cells
- save_aggregate / save_trials_csv: serialisation correctness
- All five plot functions: no crash, returns Figure, saves file
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import AggregateResult, ExperimentConfig, RTAResult, SimResult, TaskSpec
from analysis import (
    aggregate_trials,
    compute_css_scores,
    css_sensitivity,
    rta_confusion_matrix,
    save_aggregate,
    save_trials_csv,
    plot_metrics_overview,
    plot_strategy_timeline,
    plot_miss_rate_vs_utilisation,
    plot_css_heatmap,
    plot_rta_confusion_matrix,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sim_result(
    experiment_id="TEST",
    trial=0,
    latency_ms=10.0,
    unavailability_ms=5.0,
    hard_misses=0,
    soft_misses=0,
    hard_activations=30,
    safety_violation=False,
    update_aborted=False,
    cpu_utilisation=0.3,
    preemption_count=10,
) -> SimResult:
    return SimResult(
        experiment_id=experiment_id,
        trial=trial, seed=trial,
        latency_ms=latency_ms,
        unavailability_ms=unavailability_ms,
        hard_deadline_misses=hard_misses,
        soft_deadline_misses=soft_misses,
        hard_activations=hard_activations,
        safety_violation=safety_violation,
        update_aborted=update_aborted,
        cpu_utilisation=cpu_utilisation,
        preemption_count=preemption_count,
    )


def _rta(schedulable=True) -> RTAResult:
    return RTAResult(
        experiment_id="TEST",
        schedulable=schedulable,
        utilisation=0.3,
        task_results=[],
    )


def _cfg(strategy="quiescence", load="normal") -> ExperimentConfig:
    task = TaskSpec("Control-A", 1, 20, 3, 6, 12, 17, 20, "hard")
    return ExperimentConfig(
        experiment_id="TEST",
        strategy=strategy,
        load=load,
        n_trials=1,
        sim_duration_ms=600.0,
        trigger_time_ms=100.0,
        update_wcet_ms=10.0,
        n_validate=3,
        patch_cost_ms=0.5,
        ctx_switch_ms=0.2,
        jitter_max_ms=0.5,
        css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
        tasks=[task],
    )


def _agg(
    strategy="quiescence",
    load="normal",
    miss_rate=0.0,
    unavail=5.0,
    latency_mean=10.0,
    latency_std=1.0,
    css_score=0.0,
    rta_predicted_unsafe=False,
    sim_observed_unsafe=False,
) -> AggregateResult:
    return AggregateResult(
        experiment_id="TEST",
        strategy=strategy,
        load=load,
        n_trials=10,
        latency_mean=latency_mean,
        latency_std=latency_std,
        latency_ci95=(latency_mean - 0.5, latency_mean + 0.5),
        latency_p5=latency_mean - 1.0,
        latency_p95=latency_mean + 1.0,
        unavail_mean=unavail,
        unavail_ci95=(unavail - 0.2, unavail + 0.2),
        miss_rate_mean=miss_rate,
        miss_rate_ci95=(miss_rate - 0.01, miss_rate + 0.01),
        css_score=css_score,
        rta_predicted_unsafe=rta_predicted_unsafe,
        sim_observed_unsafe=sim_observed_unsafe,
    )


# ---------------------------------------------------------------------------
# aggregate_trials
# ---------------------------------------------------------------------------

class TestAggregateTrials:
    def test_single_result_basic_fields(self):
        r = _sim_result(latency_ms=20.0, unavailability_ms=10.0)
        agg = aggregate_trials(_cfg(), [r], _rta())
        assert agg.experiment_id == "TEST"
        assert agg.strategy == "quiescence"
        assert agg.load == "normal"
        assert agg.n_trials == 1
        assert agg.latency_mean == pytest.approx(20.0)
        assert agg.unavail_mean == pytest.approx(10.0)

    def test_css_initialised_to_zero(self):
        agg = aggregate_trials(_cfg(), [_sim_result()], _rta())
        assert agg.css_score == pytest.approx(0.0)

    def test_mean_latency_across_three_trials(self):
        results = [_sim_result(trial=i, latency_ms=float(v))
                   for i, v in enumerate([10.0, 20.0, 30.0])]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.latency_mean == pytest.approx(20.0)

    def test_latency_std_correct(self):
        # population std of [10, 20, 30] = sqrt(200/3) ≈ 8.165
        results = [_sim_result(trial=i, latency_ms=float(v))
                   for i, v in enumerate([10.0, 20.0, 30.0])]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.latency_std == pytest.approx(np.std([10.0, 20.0, 30.0]))

    def test_ci95_bounds_for_n3(self):
        vals = [10.0, 20.0, 30.0]
        results = [_sim_result(trial=i, latency_ms=v) for i, v in enumerate(vals)]
        agg = aggregate_trials(_cfg(), results, _rta())
        n, mean, std = 3, 20.0, np.std(vals)
        hw = 1.96 * std / math.sqrt(n)
        assert agg.latency_ci95[0] == pytest.approx(mean - hw)
        assert agg.latency_ci95[1] == pytest.approx(mean + hw)

    def test_ci95_equals_mean_for_single_result(self):
        agg = aggregate_trials(_cfg(), [_sim_result(latency_ms=42.0)], _rta())
        assert agg.latency_ci95[0] == pytest.approx(42.0)
        assert agg.latency_ci95[1] == pytest.approx(42.0)

    def test_percentiles(self):
        vals = [float(v) for v in range(1, 11)]   # 1..10
        results = [_sim_result(trial=i, latency_ms=v) for i, v in enumerate(vals)]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.latency_p5  == pytest.approx(np.percentile(vals,  5))
        assert agg.latency_p95 == pytest.approx(np.percentile(vals, 95))

    def test_miss_rate_is_per_trial_ratio(self):
        # Trial 0: 1 miss / 10 activations = 0.1
        # Trial 1: 2 miss / 10 activations = 0.2
        # mean miss_rate should be 0.15 (not 3/20 = 0.15 — coincidentally same here)
        results = [
            _sim_result(trial=0, hard_misses=1,  hard_activations=10),
            _sim_result(trial=1, hard_misses=2,  hard_activations=10),
        ]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.miss_rate_mean == pytest.approx(0.15)

    def test_miss_rate_handles_zero_activations(self):
        r = _sim_result(hard_misses=0, hard_activations=0)
        agg = aggregate_trials(_cfg(), [r], _rta())
        assert agg.miss_rate_mean == pytest.approx(0.0)

    def test_rta_predicted_unsafe_when_not_schedulable(self):
        agg = aggregate_trials(_cfg(), [_sim_result()], _rta(schedulable=False))
        assert agg.rta_predicted_unsafe is True

    def test_rta_predicted_safe_when_schedulable(self):
        agg = aggregate_trials(_cfg(), [_sim_result()], _rta(schedulable=True))
        assert agg.rta_predicted_unsafe is False

    def test_sim_observed_unsafe_true_when_any_violation(self):
        results = [
            _sim_result(trial=0, safety_violation=False),
            _sim_result(trial=1, safety_violation=True),
        ]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.sim_observed_unsafe is True

    def test_sim_observed_unsafe_false_when_no_violation(self):
        results = [_sim_result(trial=i, safety_violation=False) for i in range(3)]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.sim_observed_unsafe is False

    def test_unavailability_mean_correct(self):
        results = [_sim_result(trial=i, unavailability_ms=float(v))
                   for i, v in enumerate([0.0, 10.0, 20.0])]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.unavail_mean == pytest.approx(10.0)

    def test_update_aborted_rate_correct(self):
        # 2 aborted out of 5 trials → 0.4
        results = [
            _sim_result(trial=0, update_aborted=True),
            _sim_result(trial=1, update_aborted=False),
            _sim_result(trial=2, update_aborted=True),
            _sim_result(trial=3, update_aborted=False),
            _sim_result(trial=4, update_aborted=False),
        ]
        agg = aggregate_trials(_cfg(), results, _rta())
        assert agg.update_aborted_rate == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# compute_css_scores
# ---------------------------------------------------------------------------

class TestComputeCssScores:
    def test_single_aggregate_css_is_zero(self):
        agg = _agg(miss_rate=0.1, unavail=5.0, latency_mean=10.0, latency_std=1.0)
        [result] = compute_css_scores([agg])
        assert result.css_score == pytest.approx(0.0)

    def test_two_configs_extremes_are_zero_and_w_sum(self):
        # low: all metrics minimal → CSS = 0
        # high: all metrics maximal → CSS = w_D + w_U + w_L = 1.0
        low  = _agg(miss_rate=0.0, unavail=0.0,  latency_mean=10.0, latency_std=0.0)
        high = _agg(miss_rate=1.0, unavail=10.0, latency_mean=10.0, latency_std=5.0)
        results = compute_css_scores([low, high],
                                     {"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2})
        scores = {r.css_score for r in results}
        assert min(scores) == pytest.approx(0.0)
        assert max(scores) == pytest.approx(1.0)

    def test_equal_configs_all_zero(self):
        aggs = [_agg(miss_rate=0.1, unavail=5.0) for _ in range(3)]
        results = compute_css_scores(aggs)
        for r in results:
            assert r.css_score == pytest.approx(0.0)

    def test_does_not_modify_originals(self):
        original = _agg(miss_rate=0.1, css_score=99.0)
        compute_css_scores([original])
        assert original.css_score == pytest.approx(99.0)

    def test_default_weights_used_when_none_passed(self):
        low  = _agg(miss_rate=0.0, unavail=0.0,  latency_mean=10.0, latency_std=0.0)
        high = _agg(miss_rate=1.0, unavail=10.0, latency_mean=10.0, latency_std=5.0)
        results_default  = compute_css_scores([low, high])
        results_explicit = compute_css_scores(
            [low, high],
            {"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
        )
        for r1, r2 in zip(results_default, results_explicit):
            assert r1.css_score == pytest.approx(r2.css_score)

    def test_deadline_only_weights(self):
        # Only deadline miss rate contributes; unavail and latency_var both 0.
        low  = _agg(miss_rate=0.0, unavail=5.0, latency_mean=10.0, latency_std=1.0)
        high = _agg(miss_rate=1.0, unavail=5.0, latency_mean=10.0, latency_std=1.0)
        results = compute_css_scores([low, high],
                                     {"deadline": 1.0, "unavail": 0.0, "latency_var": 0.0})
        scores = sorted(r.css_score for r in results)
        assert scores[0] == pytest.approx(0.0)
        assert scores[1] == pytest.approx(1.0)

    def test_zero_latency_mean_l_var_handled(self):
        aggs = [_agg(latency_mean=0.0, latency_std=0.0)]
        [result] = compute_css_scores(aggs)
        assert not math.isnan(result.css_score)


# ---------------------------------------------------------------------------
# css_sensitivity
# ---------------------------------------------------------------------------

class TestCssSensitivity:
    def test_returns_four_variants(self):
        aggs = [_agg()]
        variants = css_sensitivity(aggs)
        assert set(variants.keys()) == {"default", "availability", "predictability", "equal"}

    def test_each_variant_is_list_of_aggregates(self):
        aggs = [_agg(), _agg(strategy="restart")]
        variants = css_sensitivity(aggs)
        for name, results in variants.items():
            assert len(results) == 2
            for r in results:
                assert isinstance(r, AggregateResult)

    def test_all_variants_sum_to_one_for_max(self):
        # When one config has strictly higher metrics than another, the
        # maximum CSS over the two should equal 1.0 for all weight vectors.
        low  = _agg(miss_rate=0.0, unavail=0.0, latency_mean=10.0, latency_std=0.0)
        high = _agg(miss_rate=1.0, unavail=10.0, latency_mean=10.0, latency_std=5.0)
        for name, results in css_sensitivity([low, high]).items():
            assert max(r.css_score for r in results) == pytest.approx(1.0), (
                f"Variant {name!r}: max CSS ≠ 1.0"
            )


# ---------------------------------------------------------------------------
# rta_confusion_matrix
# ---------------------------------------------------------------------------

class TestRtaConfusionMatrix:
    def test_all_true_negatives(self):
        aggs = [_agg(rta_predicted_unsafe=False, sim_observed_unsafe=False)] * 5
        cm = rta_confusion_matrix(aggs)
        assert cm == {"TP": 0, "FP": 0, "TN": 5, "FN": 0}

    def test_all_true_positives(self):
        aggs = [_agg(rta_predicted_unsafe=True, sim_observed_unsafe=True)] * 3
        cm = rta_confusion_matrix(aggs)
        assert cm == {"TP": 3, "FP": 0, "TN": 0, "FN": 0}

    def test_false_negative_detected(self):
        agg = _agg(rta_predicted_unsafe=False, sim_observed_unsafe=True)
        cm = rta_confusion_matrix([agg])
        assert cm["FN"] == 1

    def test_false_positive_detected(self):
        agg = _agg(rta_predicted_unsafe=True, sim_observed_unsafe=False)
        cm = rta_confusion_matrix([agg])
        assert cm["FP"] == 1

    def test_mixed_counts_sum_to_total(self):
        aggs = [
            _agg(rta_predicted_unsafe=False, sim_observed_unsafe=False),
            _agg(rta_predicted_unsafe=True,  sim_observed_unsafe=True),
            _agg(rta_predicted_unsafe=False, sim_observed_unsafe=True),
            _agg(rta_predicted_unsafe=True,  sim_observed_unsafe=False),
        ]
        cm = rta_confusion_matrix(aggs)
        assert sum(cm.values()) == 4
        assert cm == {"TP": 1, "FP": 1, "TN": 1, "FN": 1}


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

class TestSerialisation:
    def test_save_aggregate_creates_valid_json(self, tmp_path):
        agg = _agg(miss_rate=0.05, unavail=10.0, css_score=0.42)
        p = tmp_path / "agg.json"
        save_aggregate(agg, p)
        data = json.loads(p.read_text())
        assert data["strategy"] == "quiescence"
        assert data["load"] == "normal"
        assert data["css_score"] == pytest.approx(0.42, abs=1e-4)

    def test_save_aggregate_all_keys_present(self, tmp_path):
        agg = _agg()
        p = tmp_path / "agg.json"
        save_aggregate(agg, p)
        data = json.loads(p.read_text())
        for key in (
            "experiment_id", "strategy", "load", "n_trials",
            "latency_mean_ms", "latency_std_ms", "latency_ci95",
            "latency_p5_ms", "latency_p95_ms",
            "unavail_mean_ms", "unavail_ci95",
            "miss_rate_mean", "miss_rate_ci95",
            "css_score", "rta_predicted_unsafe", "sim_observed_unsafe",
            "update_aborted_rate",
        ):
            assert key in data, f"Missing key: {key!r}"

    def test_save_trials_csv_header_and_rows(self, tmp_path):
        results = [_sim_result(trial=i) for i in range(3)]
        p = tmp_path / "trials.csv"
        save_trials_csv(results, p)
        lines = p.read_text().splitlines()
        assert len(lines) == 4  # header + 3 data rows
        assert "experiment_id" in lines[0]
        assert "latency_ms" in lines[0]

    def test_save_trials_csv_values_correct(self, tmp_path):
        r = _sim_result(trial=7, latency_ms=42.5)
        p = tmp_path / "trials.csv"
        save_trials_csv([r], p)
        lines = p.read_text().splitlines()
        assert "42.5" in lines[1]
        assert "7" in lines[1]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

class TestFigures:
    """Smoke tests: figures must return a Figure object and, when given a path,
    create the file without raising an exception."""

    def _two_aggs(self) -> list[AggregateResult]:
        return [
            _agg(strategy="restart",    load="normal", miss_rate=0.0, unavail=10.0),
            _agg(strategy="quiescence", load="normal", miss_rate=0.0, unavail=5.0),
        ]

    def _full_matrix_aggs(self) -> list[AggregateResult]:
        """2×3 grid: 2 strategies × 3 loads."""
        aggs = []
        for s in ["restart", "quiescence"]:
            for l in ["normal", "high", "sat"]:
                aggs.append(_agg(strategy=s, load=l,
                                 miss_rate=0.0 if l == "normal" else 0.1,
                                 unavail=5.0))
        return compute_css_scores(aggs)

    def test_metrics_overview_returns_figure(self):
        import matplotlib.pyplot as plt
        aggs = compute_css_scores(self._two_aggs())
        fig = plot_metrics_overview(aggs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_metrics_overview_saves_file(self, tmp_path):
        import matplotlib.pyplot as plt
        aggs = compute_css_scores(self._two_aggs())
        p = tmp_path / "fig1.png"
        fig = plot_metrics_overview(aggs, output_path=p)
        assert p.exists()
        plt.close(fig)

    def test_strategy_timeline_returns_figure(self):
        import matplotlib.pyplot as plt
        cfg = _cfg(strategy="quiescence", load="normal")
        # add more realistic tasks
        from models import TaskSpec
        cfg = ExperimentConfig(
            experiment_id="TEST", strategy="quiescence", load="normal",
            n_trials=1, sim_duration_ms=600.0, trigger_time_ms=100.0,
            update_wcet_ms=10.0, n_validate=3, patch_cost_ms=0.5,
            ctx_switch_ms=0.2, jitter_max_ms=0.5,
            css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
            tasks=[
                TaskSpec("Control-A",     1, 20,  3, 6,  12, 17, 20,  "hard"),
                TaskSpec("Control-B",     2, 40,  2, 4,   8, 12, 40,  "hard"),
                TaskSpec("Monitor",       4, 100, 4, 8,   8,  8, 100, "soft"),
                TaskSpec("Update-Manager",7, 0,   0, 10, 10, 10,   0, "background"),
            ],
        )
        fig = plot_strategy_timeline(cfg, sim_duration_ms=200.0)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_strategy_timeline_saves_file(self, tmp_path):
        import matplotlib.pyplot as plt
        cfg = _cfg()
        p = tmp_path / "fig2.png"
        fig = plot_strategy_timeline(cfg, output_path=p)
        assert p.exists()
        plt.close(fig)

    def test_miss_rate_vs_utilisation_returns_figure(self):
        import matplotlib.pyplot as plt
        fig = plot_miss_rate_vs_utilisation(self._full_matrix_aggs())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_miss_rate_vs_utilisation_saves_file(self, tmp_path):
        import matplotlib.pyplot as plt
        p = tmp_path / "fig3.png"
        fig = plot_miss_rate_vs_utilisation(self._full_matrix_aggs(), output_path=p)
        assert p.exists()
        plt.close(fig)

    def test_css_heatmap_returns_figure(self):
        import matplotlib.pyplot as plt
        fig = plot_css_heatmap(self._full_matrix_aggs())
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_css_heatmap_saves_file(self, tmp_path):
        import matplotlib.pyplot as plt
        p = tmp_path / "fig4.png"
        fig = plot_css_heatmap(self._full_matrix_aggs(), output_path=p)
        assert p.exists()
        plt.close(fig)

    def test_rta_confusion_matrix_returns_figure(self):
        import matplotlib.pyplot as plt
        aggs = [
            _agg(rta_predicted_unsafe=False, sim_observed_unsafe=False),
            _agg(rta_predicted_unsafe=True,  sim_observed_unsafe=True),
            _agg(rta_predicted_unsafe=False, sim_observed_unsafe=True),
        ]
        fig = plot_rta_confusion_matrix(aggs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_rta_confusion_matrix_saves_file(self, tmp_path):
        import matplotlib.pyplot as plt
        aggs = [_agg(rta_predicted_unsafe=False, sim_observed_unsafe=False)]
        p = tmp_path / "fig5.png"
        fig = plot_rta_confusion_matrix(aggs, output_path=p)
        assert p.exists()
        plt.close(fig)
