# DSU Simulation Framework

A reproducible benchmarking framework for evaluating Dynamic Software Update (DSU)
strategies in fixed-priority real-time systems.  The framework has three layers:

| Layer | What it does |
|-------|-------------|
| **RTA** | Worst-case response time analysis — predicts schedulability before the update |
| **Simulation** | SimPy discrete-event simulation — models DSU strategy behaviour over many trials |
| **Execution** | Real workload runner — applies updates to a live process and measures actual impact |

The execution layer is optional.  The RTA and simulation layers run without it.

## Requirements

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

The execution layer additionally requires:

| Package | Purpose |
|---------|---------|
| `psutil>=5.9` | Process metric collection |
| `httpx>=0.24` | HTTP workload generation |
| `docker>=6.0` | Docker isolation (optional; only needed when `isolation: docker`) |

Docker itself must be installed and running on the host when `isolation: docker` is
configured.  With `isolation: native` the Docker SDK is not used.

## Quick start — single experiment

```bash
python src/run_experiment.py config/default.yaml
```

Results are written to `results/<experiment_id>_<timestamp>/`:

| File | Contents |
|------|----------|
| `rta_result.json` | Pre-update schedulability analysis |
| `trials.csv` | Raw per-trial metrics |
| `aggregate_result.json` | Summary statistics and CSS score |
| `fig_timeline.png` | Representative task execution timeline |

## Batch run — all 12 main-experiment configurations

```bash
python src/run_experiment.py config/experiments/ --output-dir results/main
```

A `results/main/summary/` directory is created with cross-experiment figures:

| File | Contents |
|------|----------|
| `fig1_overview.png` | Latency, unavailability, miss rate, CSS (Fig 1) |
| `fig3_miss_rate.png` | Miss rate vs CPU utilisation (Fig 3) |
| `fig4_heatmap.png` | CSS heatmap — strategy × load (Fig 4) |
| `fig5_confusion.png` | RTA prediction confusion matrix (Fig 5) |
| `css_sensitivity.json` | CSS scores under four weight vectors (§8.3) |

When execution results are present, a sixth figure is added:

| File | Contents |
|------|----------|
| `fig6_cross_layer.png` | Simulation vs execution comparison with deviation annotations (Fig 6) |

## Execution layer

The execution layer runs real workloads against a live target process, applies the
configured DSU strategy at a trigger point, and records wall-clock timing and system
metrics.  Results are compared against the simulation layer to produce a **fidelity
score** measuring how well the simulator predicts real behaviour.

### Enabling the execution layer

Add an `execution` block to any YAML config:

```yaml
execution:
  enabled: true
  isolation: native          # native | docker
  duration_sec: 120
  warmup_sec: 10
  trials: 30

  system:
    launch_script: ./scripts/launch_system.sh
    baseline_path: ./systems/baseline/app
    updated_path:  ./systems/updated/app

  workload:
    type: http               # http | synthetic | realtime
    request_rate: 500
    concurrency: 50
    seed: 42

  update:
    trigger_after_sec: 60
    apply_script: ./scripts/apply_patch.sh   # livepatch only

  monitoring:
    sample_interval_ms: 100
    collect_perf: false      # true requires Linux perf
```

When `enabled: false` or the block is absent, the pipeline is identical to the
pre-execution behaviour.

### Workload types

| Type | What it does | Key parameters |
|------|-------------|----------------|
| `synthetic` | CPU-bound FFT work across N threads | `thread_count`, `intensity` |
| `http` | HTTP POST requests with token-bucket rate limiting | `request_rate`, `concurrency` |
| `realtime` | Periodic threads at a fixed interval | `period_ms`, `computation_ms` |

### Isolation modes

| Mode | Requirement | Notes |
|------|------------|-------|
| `native` | None | Target runs as a subprocess on the host |
| `docker` | Docker daemon + `docker` Python SDK | Each trial runs in a fresh container |

### Per-experiment output (execution layer)

Each execution trial writes to the same `results/<experiment_id>_<timestamp>/`
directory as the simulation output:

| File | Contents |
|------|----------|
| `exec_trial_<N>.json` | ExecutionResult for trial N |
| `exec_trial_<N>_events.json` | Timestamped event log for trial N |
| `exec_trial_<N>_metrics.csv` | Full psutil time-series for trial N |
| `exec_aggregate.json` | Execution-layer aggregate statistics |
| `cross_layer_comparison.json` | Simulation vs execution divergence and fidelity score |

### Cross-layer metrics

`cross_layer_comparison.json` maps simulation metrics to their execution-layer
equivalents and reports a per-metric deviation and an overall fidelity score:

| Simulation metric | Execution metric |
|-------------------|-----------------|
| `hard_deadline_misses` rate | `timeout_count` per trial |
| `cpu_utilisation` | `cpu_utilization_mean` |
| `latency_ms` | `update_latency_mean_ms` |
| `preemption_count` | `context_switches_mean` |
| `unavailability_ms` | `downtime_mean_ms` |

**Fidelity score**: `1 - mean(clamped deviations)`.  A score of 1.0 means perfect
agreement between the simulator and the real system; 0.0 means complete divergence.

## Running the test suite

```bash
python -m pytest tests/ -v
```

The execution-layer tests (51 tests) run without a live target process and without
Docker.  The workload generators and event logger are exercised against in-process
stubs.

## DSU strategies evaluated

| Strategy | Unavailability | Description |
|----------|---------------|-------------|
| Restart (baseline) | Full update window | Suspend all hard tasks; apply update; resume |
| Quiescence | Update WCET only | Wait for natural task completion, then apply update |
| Live Patch | None | Redirect function pointer at next period boundary |
| Versioned Execution | None | Run shadow task for N_validate periods; terminate primary on success |

## Load conditions

| Label | Approx. CPU | Description |
|-------|-------------|-------------|
| `normal` | ~30 % | Baseline, well within schedulable region |
| `high` | ~60 % | Elevated load, system remains schedulable |
| `sat` | ~85 % | Near-saturation, approaches FPS schedulability bound |

## Configuration format

```yaml
experiment_id: E05
strategy: quiescence   # restart | quiescence | livepatch | versioned
load: high             # normal | high | sat
n_trials: 50
sim_duration_ms: 600
trigger_time_ms: 100

update:
  wcet_ms: 10
  n_validate: 3        # versioned execution only
  patch_cost_ms: 0.5   # livepatch only

scheduler:
  ctx_switch_ms: 0.2
  jitter_max_ms: 0.5

css_weights:
  deadline: 0.50
  unavailability: 0.30
  latency_variance: 0.20

tasks:
  - name: Control-A
    priority: 1
    period_ms: 20
    bcet_ms: 3
    wcet_normal: 6
    wcet_high: 12
    wcet_sat: 17
    deadline_ms: 20
    criticality: hard
  # ... remaining tasks

# Optional: add an execution block to enable the execution layer
# execution:
#   enabled: true
#   ...
```

## Reproducibility

Every simulation trial uses `seed = trial_index` as its random seed, and every
execution trial uses `seed = trial_index + exec_cfg.seed`.  Re-running with the same
configuration file and the same version of the code produces identical simulation
results.  Execution results are subject to host OS scheduling noise.

## Project structure

```
dsu-sim/
  config/              YAML experiment configurations
  execution/           Execution layer package
    events.py          Timestamped event logger
    monitor.py         psutil background metric collector
    launcher.py        Process / container start & stop
    workload.py        Workload generators (synthetic, HTTP, realtime)
    updater.py         DSU strategy runtime application
    orchestrator.py    Per-trial lifecycle controller
    analysis.py        Execution-layer result aggregation
  src/
    models.py          Shared dataclasses (all three layers)
    rta.py             Module 1: Schedulability analyser
    simulator.py       Module 2: SimPy behavioural simulator
    analysis.py        Module 3: Statistical analyser and figures
    cross_layer.py     Simulation ↔ execution divergence and fidelity
    run_experiment.py  Orchestration entry point
  tests/               Unit and integration tests
  requirements.txt
  README.md
```


### Preemptive scheduling model

The simulation CPU uses SimPy's `PreemptiveResource`. A higher-priority job
interrupts a lower-priority job; the interrupted job retains its remaining
execution demand and resumes when the CPU becomes available. Preemption counts
record actual interruptions, not ordinary CPU acquisitions. The regression
test `tests/test_preemptive_cpu.py` checks that a high-priority arrival
preempts a low-priority job and that the low-priority job later resumes.

The response-time analysis includes one dispatch/context-switch cost per
periodic job, matching the simulator's current per-job overhead convention.
This is a model-consistency improvement, not a formal schedulability proof.
Update-specific interference and other modelling assumptions still require
separate validation before analytical predictions are presented as guarantees.


### No-update counterfactual baseline

Set `strategy: none` in an experiment YAML to run the periodic workload and
plant model without triggering a software update. This is the reference
condition for seed-matched comparisons with DSU strategies. It reports zero
update latency and unavailability by construction; deadline misses, plant
invariant violations, and CPU utilisation are still measured over the full
simulation horizon. Use identical task, load, drift, scheduler, duration, and
trial-seed settings in baseline and treatment configurations. Seed matching
alone does not prove identical realised execution traces when treatment
behaviour changes task execution; interpret paired differences as controlled
simulation contrasts under the implemented activation-indexed random streams,
not as formal causal guarantees.


### Running a paired no-update comparison

Create two YAML files with identical workload, task, timing, drift, and trial
settings. Set `strategy: none` in the baseline and select one DSU strategy
(`restart`, `quiescence`, `livepatch`, or `versioned`) in the treatment.
Then run:

```bash
python analysis/run_paired_experiment.py \
  --baseline config/no_update.yaml \
  --treatment config/restart.yaml \
  --output-dir results/paired_restart
```

The runner disables convergence stopping and writes
`baseline_trials.csv`, `treatment_trials.csv`, and
`paired_analysis.json`. It reports seed-paired differences for hard deadline
misses, control-value violations, CPU utilisation, safety-violation incidence,
and update-abort incidence. This is a seed-matched simulation contrast, not a
formal causal guarantee or a claim that all realised event traces are
identical.
