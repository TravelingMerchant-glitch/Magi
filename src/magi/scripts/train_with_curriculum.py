#!/usr/bin/env python3
"""
Curriculum-Driven Training Script — HUM-GPT × 6W1H

**Source:** DeepSeek conversation export (2026-05), File 2 — extracted and archived 2026-06-14.
**Status:** ARCHIVAL DRAFT — needs adaptation to canonical magi package before use.
**Adaptation needed:**
  - Replace `hum_gpt.*` imports with `magi.*`
  - Wire to actual HumGPTForCausalLM.forward() when MoE + taxonomy cross-attn are implemented
  - Replace placeholder InterrogativeTokenizer with actual implementation
  - Replace CurriculumController, ReplayBuffer, ConsolidationLoop, PriorStore stubs
  - Test on tiny preset before scaling

Architecture:
  1. CurriculumDataset         — interrogative-tagged, level-aware data loading
  2. CurriculumTrainingArguments — extended HF TrainingArguments with curriculum/replay/compaction params
  3. LiveCompactor             — importance-based pruning with EMA tracking and safety rollback
  4. CurriculumTrainer         — main loop: wake (train) → sleep (replay) → compact (prune) → advance (level up)

Pipeline per training step:
  Forward pass (with interrogative tags + confidence mask)
  → Loss with interrogative-conditioned weighting
  → Backward + gradient clip + optimizer step
  → Update importance scores (for LiveCompactor)
  → Store episode in ReplayBuffer (Level 2+)
  → Every N steps: sleep phase (REM/NREM replay consolidation)
  → Every M steps: live compaction (prune low-importance weights)
  → Check level advancement (metric-gated)

The 5-level curriculum:
  L0 (Sensorimotor):  WHAT only   — Brainstem+Occipital+Thalamus+Motor
  L1 (Spatial):       +WHERE/WHICH — Parietal unlocks
  L2 (Episodic):      +WHEN        — Temporal unlocks, replay begins
  L3 (Causal):        +WHY         — Limbic unlocks
  L4 (Procedural):    +HOW         — Frontal+Cerebellar unlock
  L5 (Self-Modelling): Full connectivity — all compartments + MotorBus
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import TrainingArguments
from transformers.optimization import get_cosine_schedule_with_warmup

# ── NOTE: These imports reference the canonical magi package.
# Replace stubs with actual implementations as they become available.
from magi.config.configuration import HumGPTConfig
from magi.model.modeling_hum_gpt import HumGPTForCausalLM

# Placeholder imports — to be implemented
try:
    from magi.tokenization.interrogative_tokenizer import InterrogativeTokenizer
except ImportError:
    InterrogativeTokenizer = None  # type: ignore

try:
    from magi.curriculum.controller import CurriculumController, InterrogativeStack
except ImportError:
    CurriculumController = None  # type: ignore
    InterrogativeStack = None  # type: ignore

try:
    from magi.memory.replay_buffer import ReplayBuffer
    from magi.memory.consolidation import ConsolidationLoop
except ImportError:
    ReplayBuffer = None  # type: ignore
    ConsolidationLoop = None  # type: ignore

try:
    from magi.differential.prior_store import PriorStore
    from magi.differential.surprise import SurpriseTracker
    from magi.differential.trust_updater import TrustUpdater
except ImportError:
    PriorStore = None  # type: ignore
    SurpriseTracker = None  # type: ignore
    TrustUpdater = None  # type: ignore

try:
    from magi.journal.journal_capture import JournalCapture
except ImportError:
    JournalCapture = None  # type: ignore

try:
    from magi.utils.ema_tracker import EMAtracker
    from magi.utils.circadian import CircadianClock
except ImportError:
    EMAtracker = None  # type: ignore
    CircadianClock = None  # type: ignore


# ═══════════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("curriculum_training.log"),
    ],
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Curriculum-Aware Dataset
# ═══════════════════════════════════════════════════════════════════════════════

class CurriculumDataset(Dataset):
    """
    Dataset that provides interrogative-tagged sequences.
    Filters data based on current curriculum level.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_length: int = 512,
        curriculum_level: int = 0,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.curriculum_level = curriculum_level

        # Load raw data
        with open(data_path, "r") as f:
            self.raw_data = [line.strip() for line in f if line.strip()]

        # Pre-tokenize with interrogative annotations
        self.encodings = []
        for text in self.raw_data:
            enc = self.tokenizer.encode_interrogative(
                text,
                add_special_tokens=True,
                max_length=max_length,
                truncation=True,
            )
            self.encodings.append(enc)

        logger.info(
            f"Loaded {len(self.raw_data)} sequences for level {curriculum_level}"
        )

    def set_curriculum_level(self, level: int):
        """Update which data subsets are active."""
        self.curriculum_level = level
        logger.info(f"Curriculum dataset advanced to level {level}")

    def __len__(self) -> int:
        return len(self.encodings)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.encodings[idx]
        return {
            "input_ids": torch.tensor(enc.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc.attention_mask, dtype=torch.long),
            "interrogative_tags": torch.tensor(
                enc.interrogative_tags, dtype=torch.long
            ),
            "confidence_mask": torch.tensor(
                enc.confidence_mask, dtype=torch.float
            ),
            "labels": torch.tensor(enc.input_ids, dtype=torch.long),
        }


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Curriculum Training Arguments
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class CurriculumTrainingArguments(TrainingArguments):
    """Extended training arguments for curriculum-based training."""

    # Curriculum
    curriculum_config_path: str = field(
        default="configs/curriculum/default_curriculum.yaml",
        metadata={"help": "Path to curriculum YAML config"},
    )
    start_level: int = field(
        default=0, metadata={"help": "Initial curriculum level"}
    )
    max_level: int = field(
        default=5, metadata={"help": "Maximum curriculum level"}
    )

    # Replay
    replay_enabled: bool = field(
        default=True, metadata={"help": "Enable offline replay consolidation"}
    )
    sleep_interval_steps: int = field(
        default=1000, metadata={"help": "Steps between sleep phases"}
    )
    sleep_duration_steps: int = field(
        default=200, metadata={"help": "Replay steps per sleep phase"}
    )

    # Differential mode
    differential_enabled: bool = field(
        default=True, metadata={"help": "Enable predictive coding differentials"}
    )
    surprise_threshold: float = field(
        default=0.3,
        metadata={"help": "Threshold for trusting prior vs evidence"},
    )

    # Live compaction
    live_compaction_enabled: bool = field(
        default=True, metadata={"help": "Compact weights during training"}
    )
    compaction_frequency: int = field(
        default=500, metadata={"help": "Steps between compaction cycles"}
    )
    compaction_prune_ratio: float = field(
        default=0.1,
        metadata={"help": "Fraction of low-usage weights to prune"},
    )

    # Journaling
    journal_path: str = field(
        default="training_journal.jsonl",
        metadata={"help": "Path for training journal"},
    )
    capture_activations: bool = field(
        default=True, metadata={"help": "Log per-compartment activations"}
    )

    # Unsloth
    use_unsloth: bool = field(
        default=False, metadata={"help": "Use Unsloth fast kernels"}
    )
    load_in_4bit: bool = field(
        default=False, metadata={"help": "Load in 4-bit quantization"}
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Live Weight Compactor
# ═══════════════════════════════════════════════════════════════════════════════

class LiveCompactor:
    """
    Compacts model weights during training without stopping.

    Uses activation-based importance scoring to prune low-usage connections
    and reallocate capacity to high-usage pathways. Different from post-hoc
    pruning: this runs interleaved with training steps, maintaining audit
    trail and reverting if loss spikes.

    Importance formula: importance = EMA(|weight × gradient|)
    """

    def __init__(
        self,
        model: nn.Module,
        prune_ratio: float = 0.1,
        importance_ema_decay: float = 0.99,
        safety_check_steps: int = 50,
        max_loss_spike: float = 0.05,
    ):
        self.model = model
        self.prune_ratio = prune_ratio
        self.importance_ema_decay = importance_ema_decay
        self.safety_check_steps = safety_check_steps
        self.max_loss_spike = max_loss_spike

        # Track importance scores per parameter
        self.importance_scores: Dict[str, torch.Tensor] = {}
        self._init_importance()

        # Audit trail
        self.compaction_log: List[Dict] = []
        self.snapshots: List[Dict[str, torch.Tensor]] = []

    def _init_importance(self):
        """Initialize EMA importance scores for all weights."""
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.dim() >= 2:
                self.importance_scores[name] = torch.zeros_like(param)

    def update_importance(self):
        """Update importance scores based on current gradients."""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in self.importance_scores and param.grad is not None:
                    current_importance = torch.abs(param.data * param.grad)
                    self.importance_scores[name] = (
                        self.importance_ema_decay * self.importance_scores[name]
                        + (1 - self.importance_ema_decay) * current_importance
                    )

    def _snapshot_weights(self, names: List[str]):
        """Save pre-compaction weights for rollback."""
        snapshot = {}
        for name in names:
            snapshot[name] = self.model.get_parameter(name).data.clone()
        self.snapshots.append(snapshot)

    def compact(self, current_loss: float) -> Dict[str, Any]:
        """Prune low-importance weights and reallocate. Returns compaction report."""
        report: Dict[str, Any] = {
            "timestamp": time.time(),
            "pre_loss": current_loss,
            "pruned_params": 0,
            "total_params": 0,
            "compartments_affected": [],
            "rollback": False,
        }

        names_to_prune = []
        for name, importance in self.importance_scores.items():
            compartment = name.split(".")[0]
            if compartment not in report["compartments_affected"]:
                report["compartments_affected"].append(compartment)

            total = importance.numel()
            k = int(total * self.prune_ratio)
            if k == 0:
                continue

            flat_importance = importance.flatten()
            threshold = torch.kthvalue(flat_importance, k).values
            mask = importance > threshold
            names_to_prune.append(name)
            report["pruned_params"] += (~mask).sum().item()
            report["total_params"] += total

        # Snapshot and apply pruning
        self._snapshot_weights(names_to_prune)
        for name in names_to_prune:
            importance = self.importance_scores[name]
            k = int(importance.numel() * self.prune_ratio)
            flat_importance = importance.flatten()
            threshold = torch.kthvalue(flat_importance, k).values
            mask = importance > threshold
            param = self.model.get_parameter(name)
            param.data.mul_(mask.float())

        self.compaction_log.append(report)
        logger.info(
            f"Compaction: pruned {report['pruned_params']}/{report['total_params']} "
            f"({100 * report['pruned_params'] / max(1, report['total_params']):.1f}%) "
            f"across {report['compartments_affected']}"
        )
        return report

    def check_and_rollback(self, post_loss: float) -> bool:
        """Rollback if loss spiked beyond threshold."""
        if self.snapshots and post_loss > self.snapshots[-1].get(
            "_loss", 0
        ) + self.max_loss_spike:
            logger.warning(
                f"Loss spike detected ({post_loss:.4f}), rolling back compaction"
            )
            snapshot = self.snapshots.pop()
            for name, weight in snapshot.items():
                if name != "_loss":
                    self.model.get_parameter(name).data.copy_(weight)
            self.compaction_log[-1]["rollback"] = True
            return True
        if self.snapshots:
            self.snapshots[-1]["_loss"] = post_loss
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Curriculum Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class CurriculumTrainer:
    """
    Trainer that orchestrates staged training across 6 interrogative levels.

    Integrates wake/sleep replay, differential surprise tracking,
    and live weight compaction — all in one continuous pipeline.
    """

    def __init__(
        self,
        model: HumGPTForCausalLM,
        config: HumGPTConfig,
        tokenizer,
        train_dataset: CurriculumDataset,
        eval_dataset: Optional[CurriculumDataset] = None,
        args: Optional[CurriculumTrainingArguments] = None,
    ):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.args = args or CurriculumTrainingArguments()

        # Curriculum controller
        if CurriculumController is not None and InterrogativeStack is not None:
            self.curriculum = CurriculumController(
                interrogative_stack=InterrogativeStack(),
                config=config,
            )
        else:
            self.curriculum = None

        self.current_level = self.args.start_level

        # Optimizer & scheduler
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=self.args.max_steps,
        )

        # Replay
        if self.args.replay_enabled and ReplayBuffer is not None:
            self.replay_buffer = ReplayBuffer(config.replay_buffer_size)
            self.consolidation_loop = ConsolidationLoop(model, config)
        else:
            self.replay_buffer = None
            self.consolidation_loop = None

        # Differential mode
        if self.args.differential_enabled and PriorStore is not None:
            self.prior_store = PriorStore(config)
            self.surprise_tracker = SurpriseTracker(config)
            self.trust_updater = TrustUpdater(config)
        else:
            self.prior_store = None
            self.surprise_tracker = None
            self.trust_updater = None

        # Live compaction
        if self.args.live_compaction_enabled:
            self.compactor = LiveCompactor(
                model,
                prune_ratio=self.args.compaction_prune_ratio,
            )
        else:
            self.compactor = None

        # Journal
        if JournalCapture is not None:
            self.journal = JournalCapture(self.args.journal_path)
        else:
            self.journal = None

        # Circadian clock
        if CircadianClock is not None:
            self.circadian = CircadianClock()
        else:
            self.circadian = None

        # Training state
        self.global_step = 0
        self.steps_in_current_level = 0
        self.level_history: List[Dict] = []
        self.best_loss = float("inf")

        # Freeze compartments above current level
        self._freeze_for_level(self.current_level)
        logger.info(
            f"CurriculumTrainer initialized at Level {self.current_level}"
        )

    def _freeze_for_level(self, level: int):
        """Freeze/unfreeze compartments based on curriculum level."""
        active = self.config.active_compartments_at_level.get(level, [])
        for name, param in self.model.named_parameters():
            compartment = name.split(".")[0]
            if compartment in getattr(self.config, "compartment_names", []):
                param.requires_grad = compartment in active

        trainable = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        logger.info(f"Level {level}: Active compartments: {active}")
        logger.info(f"Trainable params: {trainable}")

    def _check_level_advancement(self, metrics: Dict[str, float]) -> bool:
        """Check if current level's advancement metric is satisfied."""
        level_config = self.config.curriculum.level_unlocks.get(
            self.current_level, {}
        )
        metric_name = level_config.get("advance_metric", "loss")
        threshold = level_config.get("advance_threshold", 0.8)
        current_value = metrics.get(metric_name, 0.0)

        if metric_name in ("loss", "perplexity"):
            satisfied = current_value < threshold
        else:
            satisfied = current_value > threshold

        min_steps = getattr(self.config.curriculum, "min_steps_per_level", 100)
        return satisfied and self.steps_in_current_level >= min_steps

    def _advance_level(self) -> bool:
        """Advance to next curriculum level."""
        if self.current_level >= self.args.max_level:
            logger.info("Already at maximum level")
            return False

        self.current_level += 1
        self.steps_in_current_level = 0
        self._freeze_for_level(self.current_level)
        self.train_dataset.set_curriculum_level(self.current_level)

        transition = {
            "step": self.global_step,
            "new_level": self.current_level,
            "interrogatives_unlocked": self.config.curriculum.level_unlocks[
                self.current_level
            ]["interrogatives"],
            "compartments_activated": self.config.active_compartments_at_level[
                self.current_level
            ],
            "timestamp": time.time(),
        }
        self.level_history.append(transition)

        if self.journal:
            self.journal.capture(
                token_type="level_transition",
                content=json.dumps(transition),
                tags=["curriculum", f"level_{self.current_level}"],
            )

        logger.info(f"══ Advanced to Level {self.current_level} ══")
        logger.info(
            f"   Interrogatives: {transition['interrogatives_unlocked']}"
        )
        logger.info(
            f"   Compartments: {transition['compartments_activated']}"
        )
        return True

    def _run_sleep_phase(self):
        """Run offline consolidation: hippocampal replay → cortical training."""
        if (
            not self.args.replay_enabled
            or self.current_level < 2
            or self.replay_buffer is None
        ):
            return

        replay_type = self.config.curriculum.level_unlocks[
            self.current_level
        ].get("replay_type", "REM_like")

        logger.info(
            f"Sleep phase: {replay_type} replay "
            f"for {self.args.sleep_duration_steps} steps"
        )

        self.model.eval()
        sleep_losses = []
        for _ in range(self.args.sleep_duration_steps):
            if replay_type == "REM_like":
                batch = self.replay_buffer.sample_rem(
                    self.args.per_device_train_batch_size,
                    temperature=0.8,
                )
            else:
                batch = self.replay_buffer.sample_nrem(
                    self.args.per_device_train_batch_size,
                    temperature=0.2,
                )

            if self.consolidation_loop:
                loss = self.consolidation_loop.step(batch)
                sleep_losses.append(loss)

            if replay_type == "NREM_like" and self.consolidation_loop:
                self.consolidation_loop.extract_schema(batch)

        avg_sleep_loss = (
            sum(sleep_losses) / len(sleep_losses) if sleep_losses else 0.0
        )

        if self.journal:
            self.journal.capture(
                token_type="sleep_phase",
                content=json.dumps(
                    {
                        "step": self.global_step,
                        "replay_type": replay_type,
                        "sleep_steps": self.args.sleep_duration_steps,
                        "avg_loss": avg_sleep_loss,
                    }
                ),
                tags=["sleep", replay_type],
            )

        logger.info(f"Sleep complete: avg loss = {avg_sleep_loss:.4f}")
        self.model.train()

    def _compute_differential(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Compute prediction error: prior belief vs current observation."""
        if (
            not self.args.differential_enabled
            or self.prior_store is None
            or self.surprise_tracker is None
            or self.trust_updater is None
        ):
            return {}

        with torch.no_grad():
            prior = self.prior_store.retrieve(batch["input_ids"])
            prior_outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                interrogative_tags=batch["interrogative_tags"],
                prior_state=prior,
            )

        surprise = self.surprise_tracker.compute(
            current_hidden=prior_outputs.hidden_states,
            prior_hidden=prior,
        )
        self.trust_updater.update(surprise, batch.get("confidence_mask"))

        return {
            "surprise": surprise,
            "trust_vector": self.trust_updater.get_trust_vector(),
        }

    def training_step(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """Single training step with interrogative loss masking and differentials."""
        self.model.train()

        # Differential mode: compute surprise before gradient step
        differentials = (
            self._compute_differential(batch)
            if self.global_step % 10 == 0
            else {}
        )

        # Forward pass
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            interrogative_tags=batch["interrogative_tags"],
            confidence_mask=batch["confidence_mask"],
            labels=batch["labels"],
            differential_mode=self.args.differential_enabled,
        )
        loss = outputs.loss

        # Interrogative-conditioned loss weighting
        if hasattr(outputs, "interrogative_losses"):
            weighted_loss = (
                outputs.interrogative_losses * batch["confidence_mask"]
            ).mean()
            loss = 0.8 * loss + 0.2 * weighted_loss

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.args.max_grad_norm
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        # Update importance scores for live compaction
        if self.compactor:
            self.compactor.update_importance()

        # Store episode in replay buffer (Level 2+)
        if self.replay_buffer and self.current_level >= 2:
            self.replay_buffer.store(
                inputs=batch["input_ids"].detach(),
                hidden_states=(
                    outputs.hidden_states.detach()
                    if hasattr(outputs, "hidden_states")
                    else None
                ),
                tags=batch["interrogative_tags"].detach(),
                loss=loss.item(),
            )

        return {
            "loss": loss.item(),
            "learning_rate": self.scheduler.get_last_lr()[0],
            "surprise": differentials.get("surprise", 0.0),
        }

    def train(self):
        """Main training loop with curriculum progression."""
        logger.info(
            f"Starting curriculum training at Level {self.current_level}"
        )
        logger.info(f"Total steps: {self.args.max_steps}")

        dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            shuffle=True,
            num_workers=4,
        )

        running_loss = 0.0
        running_surprise = 0.0

        for epoch in range(int(self.args.num_train_epochs)):
            for batch in dataloader:
                self.global_step += 1
                self.steps_in_current_level += 1

                # Training step
                metrics = self.training_step(batch)
                running_loss = (
                    0.9 * running_loss + 0.1 * metrics["loss"]
                )
                running_surprise = (
                    0.9 * running_surprise
                    + 0.1 * metrics.get("surprise", 0.0)
                )

                # Journal
                if self.global_step % self.args.logging_steps == 0 and self.journal:
                    self.journal.capture(
                        token_type="training_step",
                        content=json.dumps(
                            {
                                "step": self.global_step,
                                "level": self.current_level,
                                "loss": metrics["loss"],
                                "running_loss": running_loss,
                                "surprise": running_surprise,
                                "lr": metrics["learning_rate"],
                                "circadian_phase": (
                                    self.circadian.phase
                                    if self.circadian
                                    else 0.0
                                ),
                            }
                        ),
                        tags=["training", f"level_{self.current_level}"],
                    )
                    logger.info(
                        f"Step {self.global_step}/{self.args.max_steps} "
                        f"[L{self.current_level}] loss={metrics['loss']:.4f} "
                        f"surprise={running_surprise:.4f}"
                    )

                # Live compaction
                if (
                    self.compactor
                    and self.global_step % self.args.compaction_frequency == 0
                    and self.global_step > 0
                ):
                    report = self.compactor.compact(running_loss)
                    if self.journal:
                        self.journal.capture(
                            token_type="compaction",
                            content=json.dumps(report),
                            tags=["compaction"],
                        )

                # Sleep phase (Level 2+)
                if (
                    self.args.replay_enabled
                    and self.global_step % self.args.sleep_interval_steps == 0
                    and self.current_level >= 2
                ):
                    self._run_sleep_phase()

                # Check level advancement
                if self._check_level_advancement(
                    {"loss": running_loss, "surprise": running_surprise}
                ):
                    if self._advance_level():
                        running_loss = 0.0
                        running_surprise = 0.0

                # Checkpoint
                if self.global_step % self.args.save_steps == 0:
                    checkpoint_dir = (
                        Path(self.args.output_dir)
                        / f"checkpoint-{self.global_step}"
                    )
                    self.model.save_pretrained(checkpoint_dir)
                    logger.info(f"Checkpoint saved to {checkpoint_dir}")

                if self.global_step >= self.args.max_steps:
                    break

            if self.global_step >= self.args.max_steps:
                break

        # Final save
        final_dir = Path(self.args.output_dir) / "final"
        self.model.save_pretrained(final_dir)
        logger.info(f"Training complete. Final model saved to {final_dir}")
        logger.info(
            f"Level transitions: {len(self.level_history)}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Entry Point
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    """CLI entry point: magi-train or python -m magi.scripts.train_with_curriculum."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Curriculum-driven training for HUM-GPT × 6W1H"
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default="tiny",
        choices=["tiny", "small", "base"],
        help="Model preset",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to training data (JSONL or text)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=10000,
        help="Maximum training steps",
    )
    parser.add_argument(
        "--start_level",
        type=int,
        default=0,
        help="Starting curriculum level",
    )
    parser.add_argument(
        "--no_replay",
        action="store_true",
        help="Disable replay consolidation",
    )
    parser.add_argument(
        "--no_differential",
        action="store_true",
        help="Disable differential mode",
    )
    parser.add_argument(
        "--no_compaction",
        action="store_true",
        help="Disable live weight compaction",
    )

    args = parser.parse_args()

    # Load config
    from magi.config.configuration import config_tiny, config_small, config_base

    config_map = {"tiny": config_tiny, "small": config_small, "base": config_base}
    config = config_map[args.config_name]()

    # Load model
    model = HumGPTForCausalLM(config)
    logger.info(f"Model loaded: {sum(p.numel()):,} parameters")

    # Load tokenizer
    if InterrogativeTokenizer is not None:
        tokenizer = InterrogativeTokenizer(config)
    else:
        raise NotImplementedError(
            "InterrogativeTokenizer not yet implemented. "
            "See src/magi/tokenization/ for planned implementation."
        )

    # Load dataset
    train_dataset = CurriculumDataset(
        data_path=args.data_path,
        tokenizer=tokenizer,
        curriculum_level=args.start_level,
    )

    # Training arguments
    training_args = CurriculumTrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        start_level=args.start_level,
        replay_enabled=not args.no_replay,
        differential_enabled=not args.no_differential,
        live_compaction_enabled=not args.no_compaction,
    )

    # Train
    trainer = CurriculumTrainer(
        model=model,
        config=config,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=training_args,
    )
    trainer.train()


if __name__ == "__main__":
    main()
