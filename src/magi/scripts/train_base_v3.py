#!/usr/bin/env python3
"""
train_base_v3.py — Train the first checkpointed V3 base model (L0→L3 curriculum).

Loads 6W1H-tagged QA data, trains a HumGPTForCausalLM through the interrogative
curriculum, saves checkpoints at each level transition, and generates a model card
with full audit trail.

Usage:
  PYTHONPATH=src python3 src/magi/scripts/train_base_v3.py
  PYTHONPATH=src python3 src/magi/scripts/train_base_v3.py --data data/6w1h_train.jsonl --steps 500
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from magi.config.configuration import config_tiny
from magi.model.modeling_hum_gpt import HumGPTForCausalLM
from magi.model.moe.expert_registry import ExpertRegistry
from magi.types import CompartmentID, CurriculumLevel, CURRICULUM_COMPARTMENTS
from magi.utils.runtime_logger import init_runtime_logger, RuntimeStats
from magi.utils.runtime_calculator import save_record, RunRecord

# ── Constants ─────────────────────────────────────────────────────────────────
DATE = datetime.now().strftime("%Y%m%d_%H%M%S")

# Curriculum levels in training order
LEVEL_ORDER = [
    (CurriculumLevel.L0_SENSORIMOTOR, "L0", 1000),
    (CurriculumLevel.L1_SPATIAL, "L1", 1000),
    (CurriculumLevel.L2_EPISODIC, "L2", 1000),
    (CurriculumLevel.L3_CAUSAL, "L3", 2000),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════════


class SixW1HDataset(Dataset):
    """Loads 6W1H-tagged JSONL data and returns tensors."""

    def __init__(self, data_path: str, max_length: int = 128):
        self.max_length = max_length
        self.records = []

        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("input_ids") and len(rec["input_ids"]) >= 2:
                        self.records.append(rec)
                except json.JSONDecodeError:
                    continue

        print(f"Loaded {len(self.records)} records from {data_path}")

        # Axis coverage stats
        axis_counts = defaultdict(int)
        for rec in self.records[:1000]:
            for name in rec.get("axis_names", []):
                axis_counts[name] += 1
        total = max(1, sum(axis_counts.values()))
        print(f"Axis coverage (first 1000): " +
              " ".join(f"{k}={100*v/total:.0f}%" for k, v in sorted(axis_counts.items())))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        ids = rec["input_ids"][:self.max_length]
        ax_ids = rec["axis_ids"][:self.max_length]

        # Pad to max_length
        L = len(ids)
        input_ids = torch.full((self.max_length,), 0, dtype=torch.long)
        axis_ids = torch.full((self.max_length,), 0, dtype=torch.long)
        labels = torch.full((self.max_length,), -100, dtype=torch.long)

        input_ids[:L] = torch.tensor(ids, dtype=torch.long)
        axis_ids[:L] = torch.tensor(ax_ids, dtype=torch.long)
        labels[:L-1] = input_ids[1:L]  # Shift for causal LM

        return {
            "input_ids": input_ids,
            "axis_ids": axis_ids,
            "labels": labels,
        }


def collate_batch(batch):
    """Stack fixed-length tensors into a batch."""
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "axis_ids": torch.stack([b["axis_ids"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Model Card
# ═══════════════════════════════════════════════════════════════════════════════


def generate_model_card(
    model: HumGPTForCausalLM,
    level_name: str,
    steps: int,
    dataset_size: int,
    total_tokens: int,
    elapsed: float,
    loss_start: float,
    loss_end: float,
    gate_stats: dict,
    axis_dist: dict,
    runtime_log_path: str,
    checkpoint_dir: str,
) -> dict:
    """Generate a model card JSON with full audit trail."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    card = {
        "model_id": f"hum_gpt_v3_base_{level_name}",
        "version": "0.3.0",
        "date": DATE,
        "architecture": "HumGPTForCausalLM",
        "config_preset": "tiny",
        "parameter_count": total_params,
        "trainable_parameter_count": trainable_params,
        "active_compartments": [c.name.lower() for c in model.model._active_compartments],
        "curriculum_level": level_name,
        "training": {
            "dataset": "qa_mixed_6w1h",
            "dataset_records": dataset_size,
            "total_training_tokens": total_tokens,
            "total_steps": steps,
            "batch_size": 4,
            "sequence_length": 128,
            "batch_tokens_per_step": 512,
            "optimizer": "AdamW",
            "learning_rate": 0.0001,
            "weight_decay": 0.01,
            "scheduler": "cosine_with_warmup",
            "warmup_steps": 200,
            "max_grad_norm": 1.0,
        },
        "performance": {
            "elapsed_seconds": round(elapsed, 1),
            "tokens_per_second": round(total_tokens / max(1, elapsed), 1),
            "device": str(next(model.parameters()).device),
            "loss_start": round(loss_start, 4),
            "loss_end": round(loss_end, 4),
            "loss_reduction_pct": round(100 * (loss_start - loss_end) / max(0.001, loss_start), 1),
        },
        "gate_statistics": gate_stats,
        "axis_coverage": axis_dist,
        "checkpoint_format": "hf_pretrained",
        "runtime_log": runtime_log_path,
        "checkpoint_dir": checkpoint_dir,
    }
    return card


# ═══════════════════════════════════════════════════════════════════════════════
# Training Loop
# ═══════════════════════════════════════════════════════════════════════════════


def train_level(
    model: HumGPTForCausalLM,
    dataloader: DataLoader,
    level: CurriculumLevel,
    level_name: str,
    n_steps: int,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    logger,
    tracker: RuntimeStats,
    output_dir: Path,
    dataset_size: int,
    global_step_offset: int = 0,
    start_step: int = 0,
) -> Tuple[float, float, dict]:
    """Train one curriculum level and save a checkpoint.

    If start_step > 0, resumes from that step (skips the first start_step steps
    without running them — used with --resume from a saved trainer_state).
    """

    # Activate compartments for this level
    registry = ExpertRegistry()
    active = registry.get_active_list(level)
    model.model._active_compartments = active
    print(f"\n{'='*60}")
    print(f"Level {level_name}: {[c.name for c in active]}")
    if start_step > 0:
        print(f"Resuming from step {start_step}/{n_steps}")
    print(f"{'='*60}")

    model.train()
    total_tokens = 0
    losses = []
    gate_snapshots = []

    data_iter = iter(dataloader)

    # Fast-forward data iterator to the resume position
    if start_step > 0:
        for _ in range(start_step):
            try:
                next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                next(data_iter)

    for step in range(start_step, n_steps):
        # Get batch (cycle through data)
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        input_ids = batch["input_ids"]
        axis_ids = batch["axis_ids"]
        labels = batch["labels"]

        optimizer.zero_grad()

        out = model(input_ids, axis_ids=axis_ids, labels=labels)
        loss = out.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # Track
        B, T = input_ids.shape
        batch_tokens = B * T
        total_tokens += batch_tokens
        losses.append(loss.item())

        # Gate snapshot
        gs = model.model._last_gate_snapshot
        if gs:
            gate_snapshots.append(gs)

        # Track tokens every step for accurate tok/s
        tracker.record_tokens(batch_tokens, step=global_step_offset + step)

        # Log every 100 steps
        if step % 100 == 0 or step == n_steps - 1:
            avg_loss = sum(losses[-100:]) / min(100, len(losses))
            tok_s = tracker.tokens_per_second if tracker.total_tokens > 0 else 0
            lr = scheduler.get_last_lr()[0]
            logger.info(
                f"[{level_name}] Step {global_step_offset+step:4d}/{global_step_offset+n_steps} | "
                f"loss={avg_loss:.4f} | tok/s={tok_s:.0f} | "
                f"elapsed={tracker.elapsed:.0f}s | lr={lr:.2e}"
            )
            tracker.record_step(
                global_step_offset + step,
                loss=avg_loss,
                active_compartments=[c.name for c in active],
                aux_loss=model.model._last_aux_loss.item() if model.model._last_aux_loss is not None else 0,
                gate_green_ratio=gs.get("l1_tokens", 0) / max(1, gs.get("total_tokens", 1)) if gs else 0,
            )

    # ── Checkpoint ──────────────────────────────────────────────────────────
    ckpt_dir = output_dir / f"v3_{level_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    logger.info(f"Checkpoint saved: {ckpt_dir}")

    # Save trainer state for resumption
    trainer_state = {
        "level_name": level_name,
        "level_value": level.value,
        "steps_completed": n_steps,
        "global_step": global_step_offset + n_steps,
        "total_tokens_level": total_tokens,
        "loss_final": sum(losses[-100:]) / min(100, len(losses)),
        "active_compartments": [c.name for c in active],
    }
    state_path = ckpt_dir / "trainer_state.json"
    with open(state_path, "w") as f:
        json.dump(trainer_state, f, indent=2)
    logger.info(f"Trainer state saved: {state_path}")

    # Gate statistics summary
    gate_summary = {}
    if gate_snapshots:
        final = gate_snapshots[-1]
        gate_summary = {
            "final_l1_tokens": final.get("l1_tokens", 0),
            "final_l2_tokens": final.get("l2_tokens", 0),
            "final_red_tokens": final.get("red_tokens", 0),
            "total_tokens_snap": final.get("total_tokens", 0),
        }

    avg_loss_final = sum(losses[-100:]) / min(100, len(losses))
    return avg_loss_final, total_tokens, gate_summary


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Train V3 base model with curriculum")
    parser.add_argument("--data", type=str, default="data/6w1h_train.jsonl",
                        help="Path to 6W1H-tagged training data")
    parser.add_argument("--output", type=str, default="output/checkpoints",
                        help="Checkpoint output directory")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from a checkpoint directory (e.g., output/checkpoints/v3_L1)")
    parser.add_argument("--steps", type=int, default=None,
                        help="Override steps per level (for quick tests)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent  # scripts -> magi -> src -> root
    data_path = project_root / args.data
    output_dir = project_root / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Logging ─────────────────────────────────────────────────────────────
    logger, tracker = init_runtime_logger(f"train_base_v3_{DATE}")
    logger.info(f"MAGI V3 Base Model Training — {DATE}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Batch: {args.batch_size} × {args.seq_len} = {args.batch_size*args.seq_len} tokens/step")

    # ── Data ────────────────────────────────────────────────────────────────
    if not data_path.exists():
        logger.error(f"Data file not found: {data_path}")
        logger.error("Run tag_qa_datasets.py first to build training data.")
        sys.exit(1)

    dataset = SixW1HDataset(str(data_path), max_length=args.seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        drop_last=True,
    )
    logger.info(f"DataLoader ready: {len(dataloader)} batches/epoch")

    # ── Model ───────────────────────────────────────────────────────────────
    resume_level_idx = 0  # Which level to start from (0 = L0)
    total_tokens_all = 0
    global_step = 0
    all_losses: Dict[str, float] = {}

    if args.resume:
        resume_dir = Path(args.resume)
        if not resume_dir.exists():
            logger.error(f"Resume checkpoint not found: {resume_dir}")
            sys.exit(1)

        logger.info(f"Resuming from: {resume_dir}")
        model = HumGPTForCausalLM.from_pretrained(str(resume_dir))
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Model loaded: {total_params:,} params")

        # Share embeddings (must re-apply after loading)
        model.model.occipital.token_embedding = model.model.embeddings.word_embeddings

        # Read trainer state to determine which level was completed
        state_path = resume_dir / "trainer_state.json"
        if state_path.exists():
            with open(state_path) as f:
                state = json.load(f)
            completed_level = state.get("level_name", "L0")
            global_step = state.get("global_step", 0)
            all_losses[completed_level] = state.get("loss_final", 0)
            logger.info(
                f"Trainer state: completed {completed_level} "
                f"({state.get('steps_completed', 0)} steps, "
                f"loss={state.get('loss_final', 0):.4f})"
            )

            # Find the next level to train
            for i, (_, name, _) in enumerate(LEVEL_ORDER):
                if name == completed_level:
                    resume_level_idx = i + 1
                    break
        else:
            # No trainer_state.json — infer from directory name
            resume_dir_name = resume_dir.name  # e.g., "v3_L1"
            for i, (_, name, _) in enumerate(LEVEL_ORDER):
                if f"v3_{name}" == resume_dir_name:
                    resume_level_idx = i
                    break
            logger.info(f"No trainer_state.json — inferred level from directory name: {resume_dir_name}")

        # Ensure Occipital embedding tie is declared for save
        if not hasattr(model, '_tied_weights_keys') or not isinstance(model._tied_weights_keys, dict):
            model._tied_weights_keys = {
                "lm_head.weight": "model.embeddings.word_embeddings.weight",
                "model.occipital.token_embedding.weight": "model.embeddings.word_embeddings.weight",
            }
    else:
        cfg = config_tiny()
        model = HumGPTForCausalLM(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Model: {total_params:,} params, vocab={cfg.vocab_size}")

        # Share embeddings between Occipital and main model (Fix 3.1)
        model.model.occipital.token_embedding = model.model.embeddings.word_embeddings
        logger.info("Occipital shares word embeddings with main model")

    # ── Optimizer ───────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ── Training ─────────────────────────────────────────────────────────────
    train_start = time.time()
    levels_to_run = LEVEL_ORDER[resume_level_idx:]

    if resume_level_idx > 0:
        logger.info(
            f"Skipping {resume_level_idx} completed level(s), "
            f"starting from {levels_to_run[0][1] if levels_to_run else 'done'}"
        )

    if not levels_to_run:
        logger.info("All curriculum levels already completed. Nothing to train.")
        return

    for level, level_name, default_steps in levels_to_run:
        n_steps = args.steps if args.steps else default_steps
        warmup = min(200, n_steps // 5)

        def lr_lambda(s):
            if s < warmup:
                return s / max(1, warmup)
            progress = (s - warmup) / max(1, n_steps - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        final_loss, level_tokens, gate_summary = train_level(
            model=model,
            dataloader=dataloader,
            level=level,
            level_name=level_name,
            n_steps=n_steps,
            optimizer=optimizer,
            scheduler=scheduler,
            logger=logger,
            tracker=tracker,
            output_dir=output_dir,
            dataset_size=len(dataset),
            global_step_offset=global_step,
        )

        all_losses[level_name] = final_loss
        total_tokens_all += level_tokens
        global_step += n_steps

        logger.info(
            f"[{level_name}] Complete: {n_steps} steps, "
            f"{level_tokens:,} tokens, loss={final_loss:.4f}"
        )

    train_elapsed = time.time() - train_start
    tok_s = total_tokens_all / max(1, train_elapsed)
    logger.info(f"\nTraining complete: {global_step} steps, {total_tokens_all:,} tokens")
    logger.info(f"Elapsed: {train_elapsed:.0f}s ({train_elapsed/3600:.1f}h)")
    logger.info(f"Throughput: {tok_s:.0f} tok/s")
    logger.info(f"Final loss: {all_losses.get('L3', 0):.4f}")

    # ── Final checkpoint ────────────────────────────────────────────────────
    final_dir = output_dir / "v3_base_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    logger.info(f"Final checkpoint: {final_dir}")

    # ── Model Card ──────────────────────────────────────────────────────────
    gate_stats = {}
    if model.model._last_gate_snapshot:
        gs = model.model._last_gate_snapshot
        gate_stats = {
            "final_green_ratio": round(
                gs.get("l1_tokens", 0) / max(1, gs.get("total_tokens", 1)), 3
            ),
            "final_l2_ratio": round(
                gs.get("l2_tokens", 0) / max(1, gs.get("total_tokens", 1)), 3
            ),
            "final_red_ratio": round(
                gs.get("red_tokens", 0) / max(1, gs.get("total_tokens", 1)), 3
            ),
        }

    # Axis coverage from dataset
    axis_dist = defaultdict(int)
    for rec in dataset.records:
        for name in rec.get("axis_names", []):
            axis_dist[name] += 1
    total_axis = max(1, sum(axis_dist.values()))
    axis_coverage = {k: round(v / total_axis, 3) for k, v in axis_dist.items()}

    runtime_log_path = str(output_dir / ".." / "logs" / f"runtime_train_base_v3_{DATE}.json")
    card = generate_model_card(
        model=model,
        level_name="L3",
        steps=global_step,
        dataset_size=len(dataset),
        total_tokens=total_tokens_all,
        elapsed=train_elapsed,
        loss_start=all_losses.get("L0", 0),
        loss_end=all_losses.get("L3", 0),
        gate_stats=gate_stats,
        axis_dist=axis_coverage,
        runtime_log_path=runtime_log_path,
        checkpoint_dir=str(final_dir),
    )

    card_path = final_dir / "model_card.json"
    with open(card_path, "w") as f:
        json.dump(card, f, indent=2)
    logger.info(f"Model card: {card_path}")

    # ── Run Record ──────────────────────────────────────────────────────────
    try:
        record = RunRecord(
            model_params=total_params,
            dataset_tokens=total_tokens_all,
            batch_size=args.batch_size * args.seq_len,
            max_steps=global_step,
            elapsed_seconds=train_elapsed,
            tokens_per_second=tok_s,
            peak_memory_mb=None,
            loss_start=all_losses.get("L0", 0),
            loss_end=all_losses.get("L3", 0),
            device="cpu",
        )
        save_record(record)
        logger.info("Run record appended to run_records.jsonl")
    except Exception as e:
        logger.warning(f"Could not save run record: {e}")

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"V3 Base Model Training Complete")
    print(f"{'='*60}")
    print(f"Checkpoint: {final_dir}")
    print(f"Model card: {card_path}")
    print(f"Level losses: {json.dumps(all_losses)}")
    print(f"Total tokens: {total_tokens_all:,}")
    print(f"Training time: {train_elapsed:.0f}s ({train_elapsed/3600:.1f}h)")
    print(f"Throughput: {tok_s:.0f} tok/s")


if __name__ == "__main__":
    main()
