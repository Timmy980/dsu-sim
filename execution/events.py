"""
Execution layer — Event logger.

All execution-layer components inject an EventLogger and call emit() to
record timestamped events.  Timestamps use time.monotonic_ns() so they are
immune to NTP adjustments and system-clock slew.  At experiment end the
accumulated list is flushed to JSON via flush().
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models import EventRecord


class EventLogger:
    """In-memory event accumulator with monotonic timestamps."""

    def __init__(self) -> None:
        self._events: list[EventRecord] = []
        self._t0_ns: int = time.monotonic_ns()

    def emit(
        self,
        event_type: str,
        component: str,
        **metadata: Any,
    ) -> EventRecord:
        """Record an event and return the EventRecord for inspection."""
        ts_ms = (time.monotonic_ns() - self._t0_ns) / 1_000_000.0
        record = EventRecord(
            timestamp_ms=ts_ms,
            event_type=event_type,
            component=component,
            metadata=dict(metadata),
        )
        self._events.append(record)
        return record

    @property
    def events(self) -> list[EventRecord]:
        return list(self._events)

    def flush(self, path: Path) -> None:
        """Serialize all events to *path* as a JSON array."""
        data = [
            {
                "timestamp_ms": e.timestamp_ms,
                "event_type":   e.event_type,
                "component":    e.component,
                "metadata":     e.metadata,
            }
            for e in self._events
        ]
        path.write_text(json.dumps(data, indent=2))
