"""
Execution layer — Process metric monitor.

Runs a background thread that samples a target process at a configurable
interval using psutil.  Collected metrics:
  - CPU utilization (process %)
  - RSS memory (MB)
  - Voluntary and involuntary context switches
  - Disk and network I/O delta counters

On stop(), the full time-series is available via get_metrics() and can be
written to CSV via write_csv().  Aggregate statistics (mean CPU, mean RSS,
total context switches) are returned by get_summary().

If collect_perf is True, the monitor will invoke `perf stat` around the
update window when mark_update_window_start/end() is called.  perf must be
available on the host; if not, a warning is printed and the call is skipped.
"""
from __future__ import annotations

import csv
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


class Monitor:
    """Background-thread metric collector for a single process."""

    def __init__(
        self,
        pid: int,
        sample_interval_ms: int = 100,
        collect_perf: bool = False,
    ) -> None:
        self._pid = pid
        self._interval_s = sample_interval_ms / 1000.0
        self._collect_perf = collect_perf

        self._samples: list[dict] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._perf_output: str = ""
        self._update_start: Optional[float] = None
        self._update_end:   Optional[float] = None

    def start(self) -> None:
        if not _PSUTIL_AVAILABLE:
            print("  [MONITOR] psutil not available — metric collection disabled.")
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def mark_update_window_start(self) -> None:
        self._update_start = time.monotonic()

    def mark_update_window_end(self) -> None:
        self._update_end = time.monotonic()
        if self._collect_perf and self._update_start is not None:
            self._run_perf()

    def _run(self) -> None:
        try:
            proc = psutil.Process(self._pid)
        except psutil.NoSuchProcess:
            return

        prev_io   = None
        prev_net  = None
        prev_ctx  = None

        while not self._stop_event.is_set():
            ts = time.monotonic()
            try:
                cpu    = proc.cpu_percent(interval=None)
                mem_mb = proc.memory_info().rss / (1024 * 1024)
                ctx    = proc.num_ctx_switches()

                vol_diff   = 0
                invol_diff = 0
                if prev_ctx is not None:
                    vol_diff   = ctx.voluntary   - prev_ctx.voluntary
                    invol_diff = ctx.involuntary  - prev_ctx.involuntary
                prev_ctx = ctx

                try:
                    io = proc.io_counters()
                    read_bytes  = io.read_bytes  - (prev_io.read_bytes  if prev_io else io.read_bytes)
                    write_bytes = io.write_bytes - (prev_io.write_bytes if prev_io else io.write_bytes)
                    prev_io = io
                except (AttributeError, psutil.AccessDenied):
                    read_bytes = write_bytes = 0

                try:
                    net = psutil.net_io_counters()
                    net_sent  = net.bytes_sent - (prev_net.bytes_sent if prev_net else net.bytes_sent)
                    net_recv  = net.bytes_recv - (prev_net.bytes_recv if prev_net else net.bytes_recv)
                    prev_net = net
                except AttributeError:
                    net_sent = net_recv = 0

                sample = {
                    "timestamp_s":    ts,
                    "cpu_pct":        cpu,
                    "mem_mb":         mem_mb,
                    "ctx_vol":        vol_diff,
                    "ctx_invol":      invol_diff,
                    "io_read_bytes":  read_bytes,
                    "io_write_bytes": write_bytes,
                    "net_sent_bytes": net_sent,
                    "net_recv_bytes": net_recv,
                }
                with self._lock:
                    self._samples.append(sample)

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

            time.sleep(self._interval_s)

    def _run_perf(self) -> None:
        duration = (self._update_end or time.monotonic()) - self._update_start
        try:
            result = subprocess.run(
                ["perf", "stat", "-p", str(self._pid), "sleep", str(max(duration, 0.1))],
                capture_output=True,
                text=True,
                timeout=duration + 5,
            )
            self._perf_output = result.stderr
        except (FileNotFoundError, subprocess.TimeoutExpired):
            print("  [MONITOR] perf not available or timed out — skipping hw counters.")

    def get_summary(self) -> dict:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {
                "cpu_utilization_mean": 0.0,
                "memory_usage_mean_mb": 0.0,
                "context_switches":     0,
            }
        cpu_vals = [s["cpu_pct"] for s in samples]
        mem_vals = [s["mem_mb"]  for s in samples]
        total_ctx = sum(s["ctx_vol"] + s["ctx_invol"] for s in samples)
        return {
            "cpu_utilization_mean": sum(cpu_vals) / len(cpu_vals),
            "memory_usage_mean_mb": sum(mem_vals) / len(mem_vals),
            "context_switches":     total_ctx,
        }

    def get_metrics(self) -> list[dict]:
        with self._lock:
            return list(self._samples)

    def write_csv(self, path: Path) -> None:
        """Write the full time-series to CSV alongside the JSON result."""
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return
        fields = list(samples[0].keys())
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(samples)
