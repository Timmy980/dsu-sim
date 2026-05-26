"""Unit tests for execution/events.py."""
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "execution"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from events import EventLogger
from models import EventRecord


class TestEventLogger:
    def test_emit_returns_event_record(self):
        logger = EventLogger()
        rec = logger.emit("test_event", "test_module", key="value")
        assert isinstance(rec, EventRecord)
        assert rec.event_type == "test_event"
        assert rec.component == "test_module"
        assert rec.metadata == {"key": "value"}

    def test_timestamps_are_monotonic(self):
        logger = EventLogger()
        records = [logger.emit(f"event_{i}", "test") for i in range(5)]
        ts = [r.timestamp_ms for r in records]
        assert ts == sorted(ts), "Timestamps must be non-decreasing"

    def test_timestamps_are_non_negative(self):
        logger = EventLogger()
        rec = logger.emit("start", "test")
        assert rec.timestamp_ms >= 0.0

    def test_events_property_returns_copy(self):
        logger = EventLogger()
        logger.emit("a", "c")
        events = logger.events
        events.append(EventRecord(0.0, "fake", "fake"))
        assert len(logger.events) == 1, "events property should return a copy"

    def test_emit_multiple_events_accumulated(self):
        logger = EventLogger()
        for i in range(10):
            logger.emit(f"type_{i}", "comp")
        assert len(logger.events) == 10

    def test_empty_metadata_default(self):
        logger = EventLogger()
        rec = logger.emit("event", "comp")
        assert rec.metadata == {}

    def test_flush_writes_valid_json(self, tmp_path):
        logger = EventLogger()
        logger.emit("workload_start", "orchestrator", trial=1)
        logger.emit("update_trigger", "orchestrator")
        logger.emit("patch_applied",  "updater", strategy="restart")

        out = tmp_path / "events.json"
        logger.flush(out)

        data = json.loads(out.read_text())
        assert isinstance(data, list)
        assert len(data) == 3
        assert data[0]["event_type"] == "workload_start"
        assert data[0]["component"]  == "orchestrator"
        assert data[0]["metadata"]   == {"trial": 1}
        assert "timestamp_ms" in data[0]

    def test_flush_json_is_sorted_by_insertion_order(self, tmp_path):
        logger = EventLogger()
        types = ["a", "b", "c", "d"]
        for t in types:
            logger.emit(t, "comp")
        out = tmp_path / "events.json"
        logger.flush(out)
        data = json.loads(out.read_text())
        assert [d["event_type"] for d in data] == types

    def test_timestamps_use_real_elapsed_time(self):
        logger = EventLogger()
        logger.emit("before", "comp")
        time.sleep(0.05)   # 50 ms
        logger.emit("after", "comp")
        events = logger.events
        diff = events[1].timestamp_ms - events[0].timestamp_ms
        assert diff >= 40.0, f"Expected ≥ 40 ms gap, got {diff:.1f} ms"
