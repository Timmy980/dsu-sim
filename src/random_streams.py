"""Stable random streams for paired discrete-event workload generation."""
from __future__ import annotations
import numpy as np


def activation_draw(seed: int, task_priority: int, activation: int,
                    stream: int) -> np.random.Generator:
    """Return a deterministic independent RNG for one activation/draw type.

    Stream 0 is release jitter; stream 1 is execution demand. Strategy-
    dependent suppression cannot shift later draws.
    """
    if activation < 0 or task_priority < 0 or stream < 0:
        raise ValueError("priority, activation, and stream must be non-negative")
    return np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(task_priority), int(activation), int(stream)]
    ))
