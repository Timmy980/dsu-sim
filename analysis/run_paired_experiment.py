"""Run seed-matched no-update and DSU treatment simulations.

Example:
  python analysis/run_paired_experiment.py --baseline config/no_update.yaml \
      --treatment config/restart.yaml --output-dir results/paired_restart
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))

from run_experiment import load_config
from rta import run_rta
from simulator import run_simulation
from analysis import save_trials_csv
from counterfactual import analyse_pair


def _comparable_config(cfg) -> dict:
    values = asdict(cfg)
    values.pop("strategy")
    values.pop("experiment_id")
    values.pop("execution", None)
    return values


def run_paired(baseline_path: Path, treatment_path: Path,
               output_dir: Path) -> dict:
    baseline_cfg = load_config(baseline_path)
    treatment_cfg = load_config(treatment_path)
    if baseline_cfg.strategy != "none":
        raise ValueError("Baseline config must set strategy: none")
    if treatment_cfg.strategy == "none":
        raise ValueError("Treatment config must use a DSU strategy")
    if _comparable_config(baseline_cfg) != _comparable_config(treatment_cfg):
        raise ValueError("Baseline and treatment configs differ beyond strategy/experiment_id/execution")
    if baseline_cfg.execution and baseline_cfg.execution.enabled:
        raise ValueError("Disable execution-layer trials for this simulation-only paired runner")
    if treatment_cfg.execution and treatment_cfg.execution.enabled:
        raise ValueError("Disable execution-layer trials for this simulation-only paired runner")

    output_dir.mkdir(parents=True, exist_ok=True)
    base_rta = run_rta(baseline_cfg)
    treat_rta = run_rta(treatment_cfg)
    base = run_simulation(baseline_cfg, base_rta, stop_on_convergence=False)
    treat = run_simulation(treatment_cfg, treat_rta, stop_on_convergence=False)
    if [r.seed for r in base] != [r.seed for r in treat]:
        raise RuntimeError("Simulation arms did not return identical seed sequences")

    base_csv = output_dir / "baseline_trials.csv"
    treat_csv = output_dir / "treatment_trials.csv"
    save_trials_csv(base, base_csv)
    save_trials_csv(treat, treat_csv)

    bdf, tdf = pd.read_csv(base_csv), pd.read_csv(treat_csv)
    outcomes = {}
    for name, binary in [
        ("hard_deadline_misses", False),
        ("control_value_violations", False),
        ("cpu_utilisation", False),
        ("safety_violation", True),
        ("update_aborted", True),
    ]:
        outcomes[name] = analyse_pair(bdf, tdf, name, binary=binary)

    report = {
        "baseline_strategy": baseline_cfg.strategy,
        "treatment_strategy": treatment_cfg.strategy,
        "n_pairs": len(base),
        "seed_policy": "trial index 0..n_trials-1; convergence stopping disabled",
        "interpretation": (
            "Seed-matched controlled simulation contrast. Activation-indexed "
            "random draws reduce stream desynchronisation, but treatment-dependent "
            "job suppression and scheduling mean identical realised execution "
            "traces are not guaranteed."
        ),
        "outcomes": outcomes,
    }
    (output_dir / "paired_analysis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_paired(args.baseline, args.treatment, args.output_dir),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
