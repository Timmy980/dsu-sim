"""
Execution layer — Application launcher.

Two backends:
  native  — subprocess.Popen() with health-check polling on a TCP port.
  docker  — Docker SDK (docker>=6.0).  Fails clearly if Docker is unavailable.

Public API:
  start(exec_cfg, binary_path, logger) -> ProcessHandle
  stop(handle, logger) -> None

ProcessHandle is a simple dataclass so callers can pass it to the monitor
and updater without knowing which backend is active.
"""
from __future__ import annotations

import shlex
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

from events import EventLogger


def _build_cmd(launch_script: str, binary_path: str) -> list[str]:
    """Build the subprocess argv from launch_script or binary_path.

    Priority:
    1. launch_script — split and use verbatim (supports any shell-style command).
    2. binary_path ending in .py — prepend sys.executable so Python scripts run
       without needing a shebang or file-association on Windows.
    3. binary_path — split and use as-is (compiled binary / shell command).
    """
    if launch_script:
        return shlex.split(launch_script)
    if not binary_path:
        raise ValueError("Neither launch_script nor binary_path is configured.")
    if binary_path.endswith(".py"):
        return [sys.executable, binary_path]
    return shlex.split(binary_path)


@dataclass
class ProcessHandle:
    pid:        int
    backend:    str          # 'native' | 'docker'
    proc:       Optional[subprocess.Popen] = field(default=None, repr=False)
    container:  Optional[Any]              = field(default=None, repr=False)
    host:       str  = "127.0.0.1"
    port:       int  = 8080


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def _wait_ready(host: str, port: int, timeout_s: float = 30.0) -> bool:
    """Poll *host:port* until a TCP connection succeeds or *timeout_s* elapses."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(0.2)
    return False


# ---------------------------------------------------------------------------
# Native backend
# ---------------------------------------------------------------------------

def _start_native(
    launch_script: str,
    binary_path: str,
    logger: EventLogger,
) -> ProcessHandle:
    cmd = _build_cmd(launch_script, binary_path)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.emit("process_launched", "launcher", pid=proc.pid, cmd=cmd)

    if not _wait_ready("127.0.0.1", 8080):
        proc.kill()
        raise RuntimeError(
            f"Target process (pid={proc.pid}) did not become ready on port 8080 within 30 s."
        )

    logger.emit("process_ready", "launcher", pid=proc.pid)
    return ProcessHandle(pid=proc.pid, backend="native", proc=proc)


def _stop_native(handle: ProcessHandle, logger: EventLogger) -> None:
    if handle.proc is None:
        return
    handle.proc.terminate()
    try:
        handle.proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        handle.proc.kill()
        handle.proc.wait()
    logger.emit("process_stopped", "launcher", pid=handle.pid)


# ---------------------------------------------------------------------------
# Docker backend
# ---------------------------------------------------------------------------

def _require_docker():
    try:
        import docker
        client = docker.from_env()
        client.ping()
        return client
    except ImportError:
        raise RuntimeError(
            "docker Python SDK is not installed.  "
            "Run:  pip install docker>=6.0"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Docker is unavailable (isolation=docker was requested): {exc}"
        )


def _start_docker(
    binary_path: str,
    logger: EventLogger,
) -> ProcessHandle:
    client = _require_docker()
    container = client.containers.run(
        binary_path,   # image name when using Docker
        detach=True,
        ports={"8080/tcp": 8080},
        auto_remove=True,
    )
    logger.emit("container_started", "launcher", container_id=container.id[:12])

    if not _wait_ready("127.0.0.1", 8080):
        container.kill()
        raise RuntimeError(
            f"Docker container {container.id[:12]} did not become ready on port 8080."
        )

    # Resolve the PID of the main process inside the container.
    top = container.top()
    pid = int(top["Processes"][0][1]) if top.get("Processes") else -1

    logger.emit("container_ready", "launcher", container_id=container.id[:12], pid=pid)
    return ProcessHandle(pid=pid, backend="docker", container=container)


def _stop_docker(handle: ProcessHandle, logger: EventLogger) -> None:
    if handle.container is None:
        return
    try:
        handle.container.stop(timeout=10)
    except Exception:
        pass
    logger.emit("container_stopped", "launcher")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def start(
    exec_cfg,
    binary_path: str,
    logger: EventLogger,
) -> ProcessHandle:
    """Launch the target application and block until it is accepting connections."""
    if exec_cfg.isolation == "docker":
        return _start_docker(binary_path, logger)
    return _start_native(exec_cfg.launch_script, binary_path, logger)


def stop(handle: ProcessHandle, logger: EventLogger) -> None:
    """Gracefully stop the target application."""
    if handle.backend == "docker":
        _stop_docker(handle, logger)
    else:
        _stop_native(handle, logger)
