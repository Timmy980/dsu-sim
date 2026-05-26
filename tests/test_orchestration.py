"""
Integration tests for the orchestration layer (run_experiment.py — Phase 6).

Coverage:
- run_experiment: output files created, returns AggregateResult
- finalise_batch: aggregate JSON written, batch summary files created, CSS scored
- main (CLI): single file, directory, bad file, no-file error
"""
import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from models import ExperimentConfig, TaskSpec
from run_experiment import (
    load_config,
    make_output_dir,
    run_experiment,
    finalise_batch,
    main,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MINIMAL_TASK = {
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


def _write_yaml(path: Path, overrides: dict | None = None) -> Path:
    base = {
        "experiment_id": "T01",
        "strategy": "restart",
        "load": "normal",
        "n_trials": 2,
        "sim_duration_ms": 100,
        "trigger_time_ms": 30,
        "tasks": [_MINIMAL_TASK.copy()],
    }
    if overrides:
        base.update(overrides)
    path.write_text(yaml.dump(base))
    return path


def _fast_cfg(strategy="restart", load="normal", experiment_id="T01") -> ExperimentConfig:
    task = TaskSpec("Control-A", 1, 20, 3, 6, 12, 17, 20, "hard")
    return ExperimentConfig(
        experiment_id=experiment_id,
        strategy=strategy,
        load=load,
        n_trials=2,
        sim_duration_ms=100.0,
        trigger_time_ms=30.0,
        update_wcet_ms=10.0,
        n_validate=2,
        patch_cost_ms=0.5,
        ctx_switch_ms=0.0,
        jitter_max_ms=0.0,
        css_weights={"deadline": 0.5, "unavail": 0.3, "latency_var": 0.2},
        tasks=[task],
    )


# ---------------------------------------------------------------------------
# run_experiment
# ---------------------------------------------------------------------------

class TestRunExperiment:
    def test_creates_rta_result_json(self, tmp_path):
        cfg = _fast_cfg()
        run_experiment(cfg, tmp_path)
        assert (tmp_path / "rta_result.json").exists()

    def test_creates_trials_csv(self, tmp_path):
        cfg = _fast_cfg()
        run_experiment(cfg, tmp_path)
        csv_path = tmp_path / "trials.csv"
        assert csv_path.exists()
        lines = csv_path.read_text().splitlines()
        assert len(lines) >= 2  # header + at least one trial

    def test_creates_timeline_figure(self, tmp_path):
        cfg = _fast_cfg()
        run_experiment(cfg, tmp_path)
        assert (tmp_path / "fig_timeline.png").exists()

    def test_returns_aggregate_result(self, tmp_path):
        from models import AggregateResult
        cfg = _fast_cfg()
        agg = run_experiment(cfg, tmp_path)
        assert isinstance(agg, AggregateResult)

    def test_aggregate_experiment_id_matches_cfg(self, tmp_path):
        cfg = _fast_cfg(experiment_id="EXP99")
        agg = run_experiment(cfg, tmp_path)
        assert agg.experiment_id == "EXP99"

    def test_aggregate_css_score_is_zero_placeholder(self, tmp_path):
        cfg = _fast_cfg()
        agg = run_experiment(cfg, tmp_path)
        assert agg.css_score == pytest.approx(0.0)

    def test_rta_json_has_required_keys(self, tmp_path):
        cfg = _fast_cfg()
        run_experiment(cfg, tmp_path)
        data = json.loads((tmp_path / "rta_result.json").read_text())
        for key in ("schedulable", "utilisation", "strategy", "load"):
            assert key in data, f"Missing key: {key!r}"

    def test_trials_csv_has_correct_header(self, tmp_path):
        cfg = _fast_cfg()
        run_experiment(cfg, tmp_path)
        header = (tmp_path / "trials.csv").read_text().splitlines()[0]
        for col in ("experiment_id", "latency_ms", "hard_deadline_misses"):
            assert col in header

    def test_all_four_strategies_run_without_error(self, tmp_path):
        for strategy in ("restart", "quiescence", "livepatch", "versioned"):
            out = tmp_path / strategy
            out.mkdir()
            cfg = _fast_cfg(strategy=strategy)
            agg = run_experiment(cfg, out)
            assert agg.strategy == strategy


# ---------------------------------------------------------------------------
# finalise_batch
# ---------------------------------------------------------------------------

class TestFinaliseBatch:
    def _run_two_experiments(self, tmp_path) -> tuple:
        cfgs = [
            _fast_cfg(strategy="restart",    load="normal", experiment_id="A"),
            _fast_cfg(strategy="quiescence", load="high",   experiment_id="B"),
        ]
        aggregates = []
        out_dirs   = []
        for cfg in cfgs:
            out = tmp_path / cfg.experiment_id
            out.mkdir()
            aggregates.append(run_experiment(cfg, out))
            out_dirs.append(out)
        return aggregates, out_dirs

    def test_creates_aggregate_json_per_experiment(self, tmp_path):
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        finalise_batch(aggs, out_dirs, summary)
        for out_dir in out_dirs:
            assert (out_dir / "aggregate_result.json").exists()

    def test_aggregate_json_has_css_score(self, tmp_path):
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        finalise_batch(aggs, out_dirs, summary)
        for out_dir in out_dirs:
            data = json.loads((out_dir / "aggregate_result.json").read_text())
            assert "css_score" in data

    def test_css_scores_sum_to_at_most_one(self, tmp_path):
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        scored = finalise_batch(aggs, out_dirs, summary)
        for a in scored:
            assert 0.0 <= a.css_score <= 1.0 + 1e-9

    def test_creates_batch_figure_files(self, tmp_path):
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        finalise_batch(aggs, out_dirs, summary)
        for fname in ("fig1_overview.png", "fig3_miss_rate.png",
                      "fig4_heatmap.png", "fig5_confusion.png"):
            assert (summary / fname).exists(), f"Missing {fname}"

    def test_creates_css_sensitivity_json(self, tmp_path):
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        finalise_batch(aggs, out_dirs, summary)
        p = summary / "css_sensitivity.json"
        assert p.exists()
        data = json.loads(p.read_text())
        assert set(data.keys()) == {"default", "availability", "predictability", "equal"}

    def test_returns_scored_aggregates(self, tmp_path):
        from models import AggregateResult
        aggs, out_dirs = self._run_two_experiments(tmp_path)
        summary = tmp_path / "summary"
        scored = finalise_batch(aggs, out_dirs, summary)
        assert len(scored) == 2
        for a in scored:
            assert isinstance(a, AggregateResult)

    def test_single_experiment_css_is_zero(self, tmp_path):
        out = tmp_path / "single"
        out.mkdir()
        cfg = _fast_cfg()
        agg = run_experiment(cfg, out)
        summary = tmp_path / "summary"
        [scored_agg] = finalise_batch([agg], [out], summary)
        # Only one config → all normalised values are 0
        assert scored_agg.css_score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# main (CLI)
# ---------------------------------------------------------------------------

class TestMain:
    def test_single_yaml_file(self, tmp_path):
        cfg_path = _write_yaml(tmp_path / "e.yaml")
        main([str(cfg_path), "--output-dir", str(tmp_path / "out")])
        # At least one experiment output dir should have been created
        out_base = tmp_path / "out"
        assert any(out_base.iterdir())

    def test_directory_of_yaml_files(self, tmp_path):
        cfg_dir = tmp_path / "cfgs"
        cfg_dir.mkdir()
        _write_yaml(cfg_dir / "e1.yaml", {"experiment_id": "E1"})
        _write_yaml(cfg_dir / "e2.yaml", {"experiment_id": "E2", "strategy": "quiescence"})
        main([str(cfg_dir), "--output-dir", str(tmp_path / "out")])
        summary = tmp_path / "out" / "summary"
        assert summary.exists()

    def test_invalid_config_exits_nonzero(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("strategy: restart\n")  # missing required fields
        with pytest.raises(SystemExit) as exc_info:
            main([str(bad), "--output-dir", str(tmp_path / "out")])
        assert exc_info.value.code != 0

    def test_no_config_files_exits_nonzero(self, tmp_path):
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        with pytest.raises(SystemExit) as exc_info:
            main([str(empty_dir), "--output-dir", str(tmp_path / "out")])
        assert exc_info.value.code != 0

    def test_summary_dir_created(self, tmp_path):
        cfg_path = _write_yaml(tmp_path / "e.yaml")
        main([str(cfg_path), "--output-dir", str(tmp_path / "out")])
        assert (tmp_path / "out" / "summary").exists()

    def test_summary_contains_figures(self, tmp_path):
        cfg_path = _write_yaml(tmp_path / "e.yaml")
        main([str(cfg_path), "--output-dir", str(tmp_path / "out")])
        summary = tmp_path / "out" / "summary"
        for fname in ("fig1_overview.png", "fig4_heatmap.png", "fig5_confusion.png"):
            assert (summary / fname).exists(), f"Missing {fname}"


# ---------------------------------------------------------------------------
# make_output_dir
# ---------------------------------------------------------------------------

class TestMakeOutputDir:
    def test_creates_directory(self, tmp_path):
        out = make_output_dir(tmp_path, "EXP01")
        assert out.exists()
        assert out.is_dir()

    def test_name_includes_experiment_id(self, tmp_path):
        out = make_output_dir(tmp_path, "EXP01")
        assert "EXP01" in out.name
