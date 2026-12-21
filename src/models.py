from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskSpec:
    name: str
    priority: int           # 1 = highest
    period_ms: float        # 0 for sporadic tasks
    bcet_ms: float
    wcet_normal: float
    wcet_high: float
    wcet_sat: float
    deadline_ms: float
    criticality: str        # 'hard' | 'soft' | 'background'


@dataclass
class ExecutionConfig:
    """Configuration for the execution layer (optional; parsed from YAML 'execution' block)."""
    enabled: bool                = False
    isolation: str               = "native"    # 'docker' | 'native'
    duration_sec: int            = 120
    launch_script: str           = ""
    baseline_path: str           = ""
    updated_path: str            = ""
    workload_type: str           = "http"      # 'http' | 'synthetic' | 'realtime'
    workload_generator: str      = ""
    request_rate: int            = 100
    concurrency: int             = 10
    seed: int                    = 42
    trigger_after_sec: int       = 60
    apply_script: str            = ""
    sample_interval_ms: int      = 100
    collect_perf: bool           = False
    trials: int                  = 30
    warmup_sec: int              = 10


@dataclass
class ExperimentConfig:
    experiment_id: str
    strategy: str           # 'restart' | 'quiescence' | 'livepatch' | 'versioned'
    load: str               # 'normal' | 'high' | 'sat'
    n_trials: int
    sim_duration_ms: float
    trigger_time_ms: float
    update_wcet_ms: float
    n_validate: int         # versioned execution only
    patch_cost_ms: float    # live patch only
    ctx_switch_ms: float
    jitter_max_ms: float
    css_weights: dict       # {'deadline': 0.5, 'unavail': 0.3, 'latency_var': 0.2}
    tasks: list[TaskSpec]
    execution: ExecutionConfig | None = None
    plant_drift_rate_per_ms: float = 0.02


@dataclass
class RTAResult:
    experiment_id: str
    schedulable: bool
    utilisation: float
    task_results: list[dict]    # per-task: name, wcrt, deadline, schedulable


@dataclass
class SimResult:
    experiment_id: str
    trial: int
    seed: int
    latency_ms: float
    unavailability_ms: float
    hard_deadline_misses: int
    soft_deadline_misses: int
    hard_activations: int       # denominator for miss rate
    safety_violation: bool
    control_value_violations: int
    monitor_detected_deadline_misses: int
    monitor_detected_cv_violations: int
    update_aborted: bool
    cpu_utilisation: float
    preemption_count: int


@dataclass
class AggregateResult:
    experiment_id: str
    strategy: str
    load: str
    n_trials: int
    latency_mean: float
    latency_std: float
    latency_ci95: tuple[float, float]
    latency_p5: float
    latency_p95: float
    unavail_mean: float
    unavail_ci95: tuple[float, float]
    miss_rate_mean: float
    miss_rate_ci95: tuple[float, float]
    css_score: float
    rta_predicted_unsafe: bool
    sim_observed_unsafe: bool
    update_aborted_rate: float = 0.0
    control_violation_rate: float = 0.0
    monitor_coverage_deadline: float = 1.0
    monitor_coverage_cv: float = 1.0


@dataclass
class ExecutionResult:
    """Metrics collected from one trial of the execution layer."""
    experiment_id: str
    strategy: str               # restart | quiescence | livepatch | versioned
    workload: str               # synthetic | http | realtime
    seed: int
    update_latency_ms: float
    downtime_ms: float
    recovery_time_ms: float
    cpu_utilization_mean: float
    memory_usage_mean_mb: float
    response_latency_mean_ms: float
    response_latency_p95_ms: float
    throughput_mean: float
    dropped_requests: int
    timeout_count: int
    error_count: int
    context_switches: int
    update_aborted: bool


@dataclass
class EventRecord:
    """Timestamped event emitted by any execution-layer component."""
    timestamp_ms: float         # monotonic clock (time.monotonic_ns() / 1e6)
    event_type: str             # e.g. "workload_start", "update_trigger", "patch_applied"
    component: str              # which module emitted this
    metadata: dict[str, Any] = field(default_factory=dict)
