import sys
from pathlib import Path
import pytest
simpy = pytest.importorskip("simpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from simulator import Metrics, _run_cpu_job


def test_higher_priority_job_preempts_and_low_priority_resumes():
    env = simpy.Environment()
    cpu = simpy.PreemptiveResource(env, capacity=1)
    metrics = Metrics()
    completed = {}

    def low():
        yield env.process(_run_cpu_job(env, cpu, 5, 5.0, metrics))
        completed["low"] = env.now

    def high():
        yield env.timeout(2.0)
        yield env.process(_run_cpu_job(env, cpu, 1, 1.0, metrics))
        completed["high"] = env.now

    env.process(low())
    env.process(high())
    env.run()
    assert completed["high"] == pytest.approx(3.0)
    assert completed["low"] == pytest.approx(6.0)
    assert metrics.preemption_count == 1
    assert metrics._cpu_busy == pytest.approx(6.0)
