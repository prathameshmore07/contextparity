"""Utility helpers for reproducibility, I/O, hashing, and resource profiling."""

from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python and NumPy PRNGs for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)


def canonical_json(obj: Any) -> str:
    """Serialize an object to deterministic, UTF-8 JSON."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_sha256(obj: Any) -> str:
    """Compute a stable SHA-256 hex digest for JSON-serializable data."""
    payload = canonical_json(obj).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Write JSON to disk, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent, sort_keys=False)
        f.write("\n")
    return out


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Write a list of dicts as UTF-8 JSON Lines."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return out


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSON Lines from disk, ignoring blank lines."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object on line {lineno} of {path}, got {type(parsed).__name__}."
                )
            rows.append(parsed)
    return rows


@dataclass
class ProfileStats:
    """Elapsed wall-clock time and peak Python memory allocation."""

    runtime_ms: float = 0.0
    peak_memory_bytes: int = 0


@contextmanager
def profile_block(*, track_memory: bool = False) -> Iterator[ProfileStats]:
    """Measure wall-clock duration and optionally peak tracemalloc bytes."""
    stats = ProfileStats()
    started_trace = False
    if track_memory and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_trace = True
    if track_memory:
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    try:
        yield stats
    finally:
        stats.runtime_ms = (time.perf_counter() - t0) * 1000.0
        if track_memory:
            _, peak = tracemalloc.get_traced_memory()
            stats.peak_memory_bytes = peak
            if started_trace:
                tracemalloc.stop()
