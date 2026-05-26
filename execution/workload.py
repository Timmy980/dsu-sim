"""
Execution layer — Workload generators.

Three generator types, all sharing the same interface:
  start()              — begin generating load (non-blocking; uses threads)
  stop()               — signal threads to stop and join
  get_metrics() -> dict — return throughput/latency/error counts

All generators accept:
  seed             — for reproducible randomness in request sizing / timing
  burst_probability — probability [0,1] of a sudden load spike each interval

Generators
----------
SyntheticGenerator — CPU-bound matrix-multiply / FFT workload on N threads.
HttpGenerator      — HTTP requests via httpx (async event loop in a thread).
RealtimeGenerator  — Periodic threads at a fixed interval doing CPU work.
"""
from __future__ import annotations

import math
import queue
import random
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Shared result accumulator
# ---------------------------------------------------------------------------

@dataclass
class _WorkloadMetrics:
    """Thread-safe accumulator for workload statistics."""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    total_requests:    int   = 0
    dropped_requests:  int   = 0
    timeout_count:     int   = 0
    error_count:       int   = 0
    _latencies_ms:     list  = field(default_factory=list, repr=False)

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self.total_requests += 1
            self._latencies_ms.append(latency_ms)

    def record_error(self, timeout: bool = False) -> None:
        with self._lock:
            self.total_requests += 1
            self.error_count += 1
            if timeout:
                self.timeout_count += 1

    def record_drop(self) -> None:
        with self._lock:
            self.dropped_requests += 1

    def summary(self, elapsed_s: float) -> dict:
        with self._lock:
            lats = list(self._latencies_ms)
        n = len(lats)
        mean_lat = (sum(lats) / n) if n else 0.0
        sorted_lats = sorted(lats)
        p95_lat = sorted_lats[int(0.95 * n)] if n else 0.0
        throughput = n / elapsed_s if elapsed_s > 0 else 0.0
        return {
            "response_latency_mean_ms": mean_lat,
            "response_latency_p95_ms":  p95_lat,
            "throughput_mean":          throughput,
            "dropped_requests":         self.dropped_requests,
            "timeout_count":            self.timeout_count,
            "error_count":              self.error_count,
        }


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class WorkloadGenerator(ABC):
    def __init__(self, seed: int, burst_probability: float = 0.0) -> None:
        self._seed = seed
        self._burst_probability = burst_probability
        self._metrics = _WorkloadMetrics()
        self._stop_event = threading.Event()
        self._start_time: Optional[float] = None

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def get_metrics(self) -> dict:
        elapsed = (time.monotonic() - self._start_time) if self._start_time else 0.0
        return self._metrics.summary(elapsed)


# ---------------------------------------------------------------------------
# Synthetic (CPU-bound) generator
# ---------------------------------------------------------------------------

class SyntheticGenerator(WorkloadGenerator):
    """Spawns *thread_count* threads doing FFT-based CPU work continuously."""

    def __init__(
        self,
        seed: int,
        thread_count: int = 4,
        intensity: int = 512,        # FFT size N; larger → more CPU
        burst_probability: float = 0.0,
    ) -> None:
        super().__init__(seed, burst_probability)
        self._thread_count = thread_count
        self._intensity = intensity
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        try:
            import numpy as np
        except ImportError:
            raise RuntimeError("numpy is required for SyntheticGenerator")

        self._stop_event.clear()
        self._start_time = time.monotonic()
        for i in range(self._thread_count):
            t = threading.Thread(
                target=self._worker,
                args=(self._seed + i,),
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _worker(self, seed: int) -> None:
        import numpy as np
        rng = np.random.default_rng(seed)
        while not self._stop_event.is_set():
            n = self._intensity
            if rng.random() < self._burst_probability:
                n *= 4   # burst: quadruple the work
            t0 = time.monotonic()
            np.fft.fft(rng.random(n))
            lat_ms = (time.monotonic() - t0) * 1000.0
            self._metrics.record(lat_ms)

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()


# ---------------------------------------------------------------------------
# HTTP generator
# ---------------------------------------------------------------------------

class HttpGenerator(WorkloadGenerator):
    """
    Sends HTTP requests to a target server using httpx.

    Rate limiting is implemented with a token-bucket approach: a dedicated
    feeder thread refills tokens at *request_rate* per second; worker threads
    consume one token per request.  When the bucket is empty, requests are
    dropped (not queued) to model a real-world load balancer behaviour.

    concurrency controls the number of parallel worker threads.
    """

    def __init__(
        self,
        seed: int,
        target_url: str = "http://127.0.0.1:8080/",
        request_rate: int = 100,
        concurrency: int = 10,
        payload_size: int = 256,
        timeout_s: float = 5.0,
        burst_probability: float = 0.0,
    ) -> None:
        super().__init__(seed, burst_probability)
        self._url = target_url
        self._request_rate = request_rate
        self._concurrency = concurrency
        self._payload_size = payload_size
        self._timeout_s = timeout_s
        self._token_bucket: queue.Queue = queue.Queue(maxsize=request_rate * 2)
        self._threads: list[threading.Thread] = []
        self._feeder_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        try:
            import httpx
        except ImportError:
            raise RuntimeError("httpx is required for HttpGenerator (pip install httpx)")

        self._stop_event.clear()
        self._start_time = time.monotonic()
        rng = random.Random(self._seed)

        self._feeder_thread = threading.Thread(
            target=self._token_feeder, daemon=True
        )
        self._feeder_thread.start()

        for i in range(self._concurrency):
            t = threading.Thread(
                target=self._worker,
                args=(rng.randint(0, 2**31),),
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _token_feeder(self) -> None:
        interval = 1.0 / self._request_rate
        while not self._stop_event.is_set():
            try:
                self._token_bucket.put_nowait(1)
            except queue.Full:
                # Queue full means workers can't consume fast enough (server
                # overloaded or down) — this is the correct place to count drops.
                self._metrics.record_drop()
            time.sleep(interval)

    def _worker(self, seed: int) -> None:
        import httpx
        rng = random.Random(seed)
        client = httpx.Client(timeout=self._timeout_s)
        try:
            while not self._stop_event.is_set():
                # Consume a token; block briefly rather than spinning
                try:
                    self._token_bucket.get(timeout=0.05)
                except queue.Empty:
                    continue  # feeder tracks drops on full bucket; workers just retry

                payload_n = self._payload_size
                if rng.random() < self._burst_probability:
                    payload_n *= 8

                data = rng.randbytes(payload_n)
                t0 = time.monotonic()
                try:
                    resp = client.post(self._url, content=data)
                    lat_ms = (time.monotonic() - t0) * 1000.0
                    if resp.status_code >= 500:
                        self._metrics.record_error()
                    else:
                        self._metrics.record(lat_ms)
                except httpx.TimeoutException:
                    self._metrics.record_error(timeout=True)
                except httpx.RequestError:
                    self._metrics.record_error()
        finally:
            client.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self._feeder_thread:
            self._feeder_thread.join(timeout=2.0)
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads.clear()


# ---------------------------------------------------------------------------
# Realtime (periodic-thread) generator
# ---------------------------------------------------------------------------

class RealtimeGenerator(WorkloadGenerator):
    """
    Spawns periodic threads that each wake up at a fixed *period_ms* interval
    and perform *computation_ms* worth of CPU work.

    A missed period (thread runs late) is counted as a deadline miss and
    recorded as a timeout so cross-layer comparison can align it with the
    simulator's hard_deadline_misses metric.
    """

    def __init__(
        self,
        seed: int,
        period_ms: float = 20.0,
        computation_ms: float = 5.0,
        thread_count: int = 3,
        burst_probability: float = 0.0,
    ) -> None:
        super().__init__(seed, burst_probability)
        self._period_s = period_ms / 1000.0
        self._computation_s = computation_ms / 1000.0
        self._thread_count = thread_count
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        self._stop_event.clear()
        self._start_time = time.monotonic()
        for i in range(self._thread_count):
            t = threading.Thread(
                target=self._periodic_worker,
                args=(self._seed + i,),
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _periodic_worker(self, seed: int) -> None:
        rng = random.Random(seed)
        next_wake = time.monotonic() + self._period_s
        while not self._stop_event.is_set():
            release = time.monotonic()
            work_s = self._computation_s
            if rng.random() < self._burst_probability:
                work_s *= 3

            # Busy-wait to simulate CPU-bound computation
            deadline = time.monotonic() + work_s
            while time.monotonic() < deadline:
                pass

            finish = time.monotonic()
            lat_ms = (finish - release) * 1000.0

            if finish > next_wake:
                # Deadline miss: this period's work ran past its deadline
                self._metrics.record_error(timeout=True)
            else:
                self._metrics.record(lat_ms)

            # Sleep until next period
            now = time.monotonic()
            sleep_time = next_wake - now
            if sleep_time > 0:
                time.sleep(sleep_time)
            next_wake += self._period_s

    def stop(self) -> None:
        self._stop_event.set()
        for t in self._threads:
            t.join(timeout=self._period_s * 3 + 1.0)
        self._threads.clear()


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_workload(
    workload_type: str,
    seed: int,
    burst_probability: float = 0.0,
    **kwargs,
) -> WorkloadGenerator:
    """Construct the appropriate generator from a config workload_type string."""
    if workload_type == "synthetic":
        return SyntheticGenerator(seed=seed, burst_probability=burst_probability, **kwargs)
    if workload_type == "http":
        return HttpGenerator(seed=seed, burst_probability=burst_probability, **kwargs)
    if workload_type == "realtime":
        return RealtimeGenerator(seed=seed, burst_probability=burst_probability, **kwargs)
    raise ValueError(f"Unknown workload type {workload_type!r}; expected synthetic|http|realtime")
