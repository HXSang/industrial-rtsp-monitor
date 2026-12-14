"""Bounded, thread-safe millisecond samples; sorting only on inspection."""

import math
import threading
from collections import deque
from statistics import median


class LatencyStats:
    def __init__(self, max_samples=256):
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._samples = {}

    def record(self, **values):
        with self._lock:
            for name, value in values.items():
                value = float(value)
                if math.isfinite(value) and value >= 0:
                    self._samples.setdefault(name, deque(maxlen=self.max_samples)).append(value)

    def snapshot(self):
        with self._lock:
            samples = {key: list(values) for key, values in self._samples.items()}
        result = {}
        for key, values in samples.items():
            ordered = sorted(values)
            n = len(ordered)
            result[key] = {"count": n, "p50_ms": median(ordered),
                           "p95_ms": ordered[math.ceil(n * 0.95) - 1],
                           "max_ms": ordered[-1]}
        return result
