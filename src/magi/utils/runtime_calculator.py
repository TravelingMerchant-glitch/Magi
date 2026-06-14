"""
Runtime Calculator — estimates training time and resources from input parameters.

Uses prior run deltas stored in LOG_DIR to estimate:
  - Tokens per second (CPU/GPU)
  - Memory per batch
  - Estimated total runtime
  - Estimated peak memory

Usage:
    from magi.utils.runtime_calculator import estimate_run

    est = estimate_run(
        model_params=6_760_000,
        dataset_tokens=10_000_000,
        batch_size=4,
        max_steps=2000,
        device="cpu",
    )
    print(f"Estimated: {est['hours']:.1f}h, {est['peak_memory_mb']:.0f}MB")
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from magi.config import LOG_DIR


@dataclass
class RunRecord:
    """Record of a completed training run for estimation."""
    model_params: int
    dataset_tokens: int
    batch_size: int
    max_steps: int
    elapsed_seconds: float
    tokens_per_second: float
    peak_memory_mb: float
    device: str = "cpu"
    loss_start: Optional[float] = None
    loss_end: Optional[float] = None


# ── Default baselines (from smoke test and prior runs) ──────────────────────

_DEFAULT_BASELINES: list[RunRecord] = [
    RunRecord(
        model_params=6_760_000,
        dataset_tokens=320,
        batch_size=2,
        max_steps=10,
        elapsed_seconds=6.6,
        tokens_per_second=49.0,
        peak_memory_mb=511.0,
        device="cpu",
        loss_start=7.61,
        loss_end=7.77,
    ),
]


def _load_records() -> list[RunRecord]:
    """Load prior run records from the log directory."""
    records = list(_DEFAULT_BASELINES)
    record_path = LOG_DIR / "run_records.jsonl"
    if record_path.exists():
        with open(record_path) as f:
            for line in f:
                if line.strip():
                    try:
                        d = json.loads(line)
                        records.append(RunRecord(**d))
                    except (json.JSONDecodeError, TypeError):
                        pass
    return records


def save_record(record: RunRecord) -> None:
    """Save a run record for future estimation."""
    record_path = LOG_DIR / "run_records.jsonl"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    with open(record_path, "a") as f:
        f.write(json.dumps(record.__dict__) + "\n")


def estimate_run(
    model_params: int,
    dataset_tokens: int,
    batch_size: int = 4,
    max_steps: int = 2000,
    device: str = "cpu",
    prior_records: Optional[list[RunRecord]] = None,
) -> dict:
    """Estimate runtime and resources for a training run.

    Uses the closest-matching prior run as a baseline and scales
    linearly by tokens and batch size.

    Args:
        model_params: Number of model parameters.
        dataset_tokens: Total tokens in dataset.
        batch_size: Per-step batch size in tokens.
        max_steps: Maximum training steps.
        device: "cpu" or "cuda".
        prior_records: Optional list of prior RunRecords (loads from disk if None).

    Returns:
        Dict with estimated hours, peak_memory_mb, tokens_per_second, steps_per_second,
        and the baseline record used for estimation.
    """
    records = prior_records or _load_records()
    if not records:
        return {
            "hours": 0.0,
            "peak_memory_mb": 0.0,
            "tokens_per_second": 0.0,
            "steps_per_second": 0.0,
            "baseline": None,
            "note": "No prior run records available",
        }

    # Find closest baseline by model params
    best = min(records, key=lambda r: abs(r.model_params - model_params))

    # Scale: tokens/sec scales roughly linearly with batch size
    tok_per_sec = best.tokens_per_second * (batch_size / max(1, best.batch_size))

    # Memory scales roughly with model params (linear)
    mem_ratio = model_params / max(1, best.model_params)
    peak_mem = best.peak_memory_mb * mem_ratio

    # Total compute: dataset_tokens / tok_per_sec
    total_seconds = dataset_tokens / max(1, tok_per_sec)
    hours = total_seconds / 3600.0

    # Steps per second
    tokens_per_step = batch_size
    steps_per_second = tok_per_sec / max(1, tokens_per_step)

    return {
        "hours": round(hours, 2),
        "hours_range": f"{round(hours * 0.7, 1)}–{round(hours * 1.3, 1)}",
        "peak_memory_mb": round(peak_mem, 0),
        "tokens_per_second": round(tok_per_sec, 1),
        "steps_per_second": round(steps_per_second, 3),
        "total_seconds": round(total_seconds, 0),
        "baseline": {
            "model_params": best.model_params,
            "tok_per_sec": best.tokens_per_second,
            "device": best.device,
        },
    }


def print_estimate(est: dict) -> None:
    """Pretty-print an estimate."""
    print(f"Runtime estimate:")
    print(f"  Tokens/sec:     {est['tokens_per_second']:.0f}")
    print(f"  Steps/sec:      {est['steps_per_second']:.3f}")
    print(f"  Total time:     {est['hours']}h (range: {est['hours_range']}h)")
    print(f"  Peak memory:    {est['peak_memory_mb']:.0f} MB")
    if est.get("baseline"):
        b = est["baseline"]
        print(f"  Based on:       {b['model_params']:,} param run @ {b['tok_per_sec']:.0f} tok/s ({b['device']})")
