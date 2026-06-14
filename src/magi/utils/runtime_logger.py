"""
Standardized Runtime Logging — paths, latency, tokens/sec, program stats.

Every script imports from here for consistent logging output.
Call `init_runtime_logger(name)` once at script start, then use the returned
logger and stats tracker throughout.

Usage:
    from magi.utils.runtime_logger import init_runtime_logger
    logger, tracker = init_runtime_logger("train_with_curriculum")

    # Track model generation
    with tracker.timed_block("forward_pass"):
        outputs = model(input_ids)

    # Log tokens/sec
    tracker.record_tokens(n_tokens, step=global_step)

    # Get summary
    tracker.summary()  # prints latency, throughput, memory stats
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# ── Canonical paths ──────────────────────────────────────────────────────────
from magi.config import LOG_DIR, OUTPUT_DIR


# ═══════════════════════════════════════════════════════════════════════════════
# Runtime Stats Tracker
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class RuntimeStats:
    """Accumulates runtime statistics across a script's lifetime."""

    script_name: str
    start_time: float = field(default_factory=time.time)
    pid: int = field(default_factory=os.getpid)

    # Token tracking
    total_tokens: int = 0
    token_history: List[Dict[str, Any]] = field(default_factory=list)

    # Latency tracking
    block_timings: Dict[str, List[float]] = field(default_factory=dict)
    step_times: List[float] = field(default_factory=list)

    # Memory tracking
    memory_samples: List[Dict[str, Any]] = field(default_factory=list)
    _tracemalloc_started: bool = False

    # Event log
    events: List[Dict[str, Any]] = field(default_factory=list)

    def start_memory_tracking(self):
        """Start tracemalloc for peak memory tracking."""
        if not self._tracemalloc_started:
            tracemalloc.start()
            self._tracemalloc_started = True

    def stop_memory_tracking(self):
        """Stop tracemalloc."""
        if self._tracemalloc_started:
            tracemalloc.stop()
            self._tracemalloc_started = False

    @contextmanager
    def timed_block(self, name: str):
        """Context manager that times a block of code.

        Usage:
            with tracker.timed_block("forward_pass"):
                outputs = model(input_ids)
        """
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.block_timings.setdefault(name, []).append(elapsed)

    def record_tokens(self, n_tokens: int, step: Optional[int] = None):
        """Record tokens processed (for throughput calculation)."""
        self.total_tokens += n_tokens
        if step is not None:
            self.token_history.append(
                {"step": step, "tokens": n_tokens, "timestamp": time.time()}
            )

    def record_step(self, step: int, loss: Optional[float] = None, **kwargs):
        """Record a training step with optional metrics."""
        now = time.time()
        self.step_times.append(now)

        entry = {
            "step": step,
            "elapsed_total": now - self.start_time,
            "tokens_total": self.total_tokens,
        }
        if loss is not None:
            entry["loss"] = loss
        entry.update(kwargs)
        self.events.append(entry)

    def sample_memory(self, label: str = ""):
        """Record current memory usage."""
        import psutil

        process = psutil.Process(self.pid)
        mem = process.memory_info()
        sample = {
            "timestamp": time.time(),
            "label": label,
            "rss_mb": mem.rss / (1024 * 1024),
            "vms_mb": mem.vms / (1024 * 1024),
        }
        if self._tracemalloc_started:
            current, peak = tracemalloc.get_traced_memory()
            sample["traced_current_mb"] = current / (1024 * 1024)
            sample["traced_peak_mb"] = peak / (1024 * 1024)

        self.memory_samples.append(sample)
        return sample

    @property
    def elapsed(self) -> float:
        """Total elapsed seconds since init."""
        return time.time() - self.start_time

    @property
    def tokens_per_second(self) -> float:
        """Average tokens per second over entire run."""
        if self.elapsed <= 0:
            return 0.0
        return self.total_tokens / self.elapsed

    @property
    def steps_per_second(self) -> float:
        """Average steps per second."""
        if self.elapsed <= 0 or len(self.step_times) <= 1:
            return 0.0
        return len(self.step_times) / self.elapsed

    def block_stats(self, name: str) -> Dict[str, float]:
        """Get timing stats for a named block."""
        times = self.block_timings.get(name, [])
        if not times:
            return {}
        return {
            "count": len(times),
            "total_s": sum(times),
            "mean_ms": (sum(times) / len(times)) * 1000,
            "min_ms": min(times) * 1000,
            "max_ms": max(times) * 1000,
        }

    def summary(self) -> Dict[str, Any]:
        """Produce a summary dict suitable for logging or JSON dump."""
        return {
            "script": self.script_name,
            "pid": self.pid,
            "elapsed_s": round(self.elapsed, 2),
            "total_tokens": self.total_tokens,
            "tokens_per_second": round(self.tokens_per_second, 1),
            "steps_per_second": round(self.steps_per_second, 3),
            "n_steps": len(self.step_times),
            "block_timings": {
                name: self.block_stats(name) for name in self.block_timings
            },
            "peak_memory_mb": (
                max(s["rss_mb"] for s in self.memory_samples)
                if self.memory_samples
                else None
            ),
        }

    def to_json(self, path: Optional[Path] = None) -> Path:
        """Write summary + events to a JSON file. Auto-generates filename if no path given."""
        if path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = LOG_DIR / f"runtime_{self.script_name}_{ts}.json"

        payload = {
            "summary": self.summary(),
            "events": self.events[-500:],  # last 500 events
            "memory_samples": self.memory_samples[-100:],  # last 100 samples
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
# Logger Setup
# ═══════════════════════════════════════════════════════════════════════════════


def init_runtime_logger(
    name: str,
    log_dir: Optional[Path] = None,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
) -> tuple[logging.Logger, RuntimeStats]:
    """Initialize standardized logging for a MAGI script.

    Returns (logger, tracker) tuple. Use logger for normal logging,
    tracker for performance/memory stats.

    Args:
        name: Script name (e.g. "train_with_curriculum").
        log_dir: Directory for log files. Defaults to LOG_DIR.
        console_level: Log level for stderr.
        file_level: Log level for the log file.

    Returns:
        (logger, stats_tracker)
    """
    log_dir = Path(log_dir or LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{name}_{ts}.log"

    # Root logger for this script
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    # Formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)-7s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Console handler (force flush for real-time monitoring)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level)
    console.setFormatter(formatter)
    # Flush after every log message — critical for background training visibility
    console.terminator = "\n"
    _orig_emit = console.emit
    def _flushing_emit(record):
        _orig_emit(record)
        console.flush()
    console.emit = _flushing_emit
    logger.addHandler(console)

    # File handler (with periodic flush)
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    _orig_file_emit = file_handler.emit
    def _flushing_file_emit(record):
        _orig_file_emit(record)
        file_handler.flush()
    file_handler.emit = _flushing_file_emit
    logger.addHandler(file_handler)

    # Tracker
    tracker = RuntimeStats(script_name=name)

    logger.info(f"══ {name} started (PID {tracker.pid}) ══")
    logger.info(f"Log: {log_path}")
    logger.info(f"Stats: {LOG_DIR}")

    return logger, tracker


# ═══════════════════════════════════════════════════════════════════════════════
# Convenience: log system info
# ═══════════════════════════════════════════════════════════════════════════════


def log_system_info(logger: logging.Logger) -> Dict[str, Any]:
    """Log available system info (torch, GPU, CPU). Call once at script start."""
    info: Dict[str, Any] = {}

    # Python
    info["python_version"] = sys.version

    # Torch
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cuda_memory_gb"] = round(
                torch.cuda.get_device_properties(0).total_mem / (1024**3), 1
            )
    except ImportError:
        info["torch_available"] = False

    # CPU
    try:
        import psutil

        info["cpu_count"] = psutil.cpu_count()
        info["ram_total_gb"] = round(
            psutil.virtual_memory().total / (1024**3), 1
        )
    except ImportError:
        pass

    logger.info(f"System: {json.dumps(info, indent=None, default=str)}")
    return info


# ═══════════════════════════════════════════════════════════════════════════════
# Token/sec callback for training loops
# ═══════════════════════════════════════════════════════════════════════════════


def log_step_metrics(
    logger: logging.Logger,
    tracker: RuntimeStats,
    step: int,
    loss: Optional[float] = None,
    *,
    batch_tokens: int = 0,
    lr: Optional[float] = None,
    **kwargs,
):
    """Standard per-step logging. Call once per training step."""
    tracker.record_tokens(batch_tokens, step=step)
    tracker.record_step(step, loss=loss, **kwargs)

    parts = [
        f"Step {step}",
        f"loss={loss:.4f}" if loss is not None else "",
        f"tok/s={tracker.tokens_per_second:.0f}",
        f"elapsed={tracker.elapsed:.0f}s",
    ]
    if lr is not None:
        parts.append(f"lr={lr:.2e}")

    logger.info(" | ".join(p for p in parts if p))
