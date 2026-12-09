"""Checkpoint and budget primitives for a single experiment directory."""

import hashlib
import json
import os
import tempfile
import threading
import time
from pathlib import Path


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seeded(seed, *parts):
    return int(digest([seed, *parts])[:8], 16) & 0x7FFFFFFF


def read(path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def save(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def jsonl(path, rows):
    atomic_text(path, "".join(encode(row) + "\n" for row in rows))


def checkpoints(folder):
    return [read(path) for path in sorted(folder.glob("*.json"))]


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self, root, hours, clock=time.monotonic):
        self.path = root / "budget.json"
        self.clock = clock
        self.started = clock()
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.state = read(self.path, {"elapsed_seconds": 0, "decisions": [], "estimates": {}})
        self.previous = self.state["elapsed_seconds"]
        self.total = hours * 3600
        old_hours = self.state.get("budget_hours")
        self.state["budget_hours"] = hours
        if old_hours is not None and old_hours != hours:
            self.state["decisions"].append({"field": "budget_hours", "before": old_hours, "after": hours,
                                            "reason": "resume_override"})
        self.flush()

    def elapsed(self):
        return self.previous + self.clock() - self.started

    def remaining(self):
        return self.total - self.elapsed()

    def reserve(self):
        return min(30 * 60, self.total / 24)

    def require(self, estimate=0):
        if self.stopped.is_set():
            raise BudgetStop("Interrupted by operator")
        if self.remaining() <= self.reserve() + estimate:
            raise BudgetStop("Wall-time budget reached the reporting reserve")

    def _flush(self):
        self.state["elapsed_seconds"] = self.elapsed()
        save(self.path, self.state)

    def flush(self):
        with self.lock:
            self._flush()

    def decision(self, field, before, after, reason):
        if before != after:
            with self.lock:
                self.state["decisions"].append({
                    "field": field, "before": before, "after": after,
                    "reason": reason, "elapsed_seconds": self.elapsed(),
                })
                self._flush()

    def estimate(self, name, value):
        with self.lock:
            self.state["estimates"][name] = value
            self._flush()
