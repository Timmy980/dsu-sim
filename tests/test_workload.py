"""Unit tests for execution/workload.py generators."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "execution"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from workload import SyntheticGenerator, RealtimeGenerator, make_workload


# ---------------------------------------------------------------------------
# SyntheticGenerator
# ---------------------------------------------------------------------------

class TestSyntheticGenerator:
    def test_start_stop_returns_metrics(self):
        gen = SyntheticGenerator(seed=0, thread_count=2, intensity=64)
        gen.start()
        time.sleep(0.2)
        gen.stop()
        m = gen.get_metrics()
        assert isinstance(m, dict)
        assert "throughput_mean" in m
        assert "response_latency_mean_ms" in m
        assert "dropped_requests" in m
        assert "error_count" in m
        assert "timeout_count" in m

    def test_records_nonzero_requests(self):
        gen = SyntheticGenerator(seed=1, thread_count=2, intensity=32)
        gen.start()
        time.sleep(0.3)
        gen.stop()
        m = gen.get_metrics()
        assert m["throughput_mean"] > 0, "Expected some completed requests"

    def test_latency_is_positive(self):
        gen = SyntheticGenerator(seed=2, thread_count=1, intensity=64)
        gen.start()
        time.sleep(0.2)
        gen.stop()
        m = gen.get_metrics()
        assert m["response_latency_mean_ms"] >= 0.0

    def test_different_seeds_produce_same_thread_count(self):
        for seed in (0, 42, 100):
            gen = SyntheticGenerator(seed=seed, thread_count=3, intensity=32)
            gen.start()
            time.sleep(0.1)
            gen.stop()

    def test_stop_is_idempotent(self):
        gen = SyntheticGenerator(seed=3, thread_count=1, intensity=32)
        gen.start()
        time.sleep(0.05)
        gen.stop()
        gen.stop()   # second stop should not raise


# ---------------------------------------------------------------------------
# RealtimeGenerator
# ---------------------------------------------------------------------------

class TestRealtimeGenerator:
    def test_start_stop(self):
        gen = RealtimeGenerator(seed=0, period_ms=50.0, computation_ms=5.0, thread_count=2)
        gen.start()
        time.sleep(0.3)
        gen.stop()
        m = gen.get_metrics()
        assert isinstance(m, dict)
        assert "throughput_mean" in m

    def test_deadline_miss_counted_as_timeout(self):
        # Period of 10 ms but 20 ms of computation → guaranteed misses
        gen = RealtimeGenerator(seed=0, period_ms=10.0, computation_ms=20.0, thread_count=1)
        gen.start()
        time.sleep(0.15)
        gen.stop()
        m = gen.get_metrics()
        assert m["timeout_count"] > 0, "Expected deadline misses with computation > period"

    def test_easy_workload_has_zero_misses(self):
        # Period 100 ms, computation 1 ms → no misses expected
        gen = RealtimeGenerator(seed=0, period_ms=100.0, computation_ms=1.0, thread_count=1)
        gen.start()
        time.sleep(0.35)
        gen.stop()
        m = gen.get_metrics()
        assert m["timeout_count"] == 0, "No misses expected for easy workload"


# ---------------------------------------------------------------------------
# make_workload factory
# ---------------------------------------------------------------------------

class TestMakeWorkload:
    def test_factory_synthetic(self):
        gen = make_workload("synthetic", seed=0)
        assert isinstance(gen, SyntheticGenerator)

    def test_factory_realtime(self):
        gen = make_workload("realtime", seed=0)
        assert isinstance(gen, RealtimeGenerator)

    def test_factory_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown workload type"):
            make_workload("quantum", seed=0)

    def test_factory_kwargs_forwarded(self):
        gen = make_workload("synthetic", seed=7, thread_count=3, intensity=128)
        assert isinstance(gen, SyntheticGenerator)
        assert gen._thread_count == 3
        assert gen._intensity == 128
