#!/usr/bin/env python3
"""
V0 Smoke Test — verifies the full MAGI training pipeline doesn't break.

Tests 10 steps of:
  1. Import + model creation
  2. Tokenizer pipeline
  3. Forward pass with axis_ids + gate bias
  4. Loss computation
  5. Backward pass
  6. Optimizer step
  7. Gate snapshot tracking
  8. Aux loss computation
  9. Runtime logging
  10. Save/load round-trip

Usage: python -m magi.scripts.smoke_test
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

# ── Add package path ────────────────────────────────────────────────────────
_pkg_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_pkg_root))

from magi.config import LOG_DIR
from magi.config.configuration import config_tiny
from magi.model.modeling_hum_gpt import HumGPTModel, HumGPTForCausalLM
from magi.tokenization.interrogative_tokenizer import InterrogativeTokenizer
from magi.utils.runtime_logger import init_runtime_logger
from magi.utils.runtime_calculator import estimate_run, save_record, RunRecord, print_estimate

logger, tracker = init_runtime_logger("smoke_test")

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> bool:
    global PASS, FAIL
    if condition:
        logger.info(f"  ✅ {name}: {detail}")
        PASS += 1
        return True
    else:
        logger.error(f"  ❌ {name}: FAILED — {detail}")
        FAIL += 1
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: Import + Model Creation
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 1: Model creation")
cfg = config_tiny()
check("config created", cfg is not None)

model = HumGPTModel(cfg)
n_params = sum(pm.numel() for pm in model.parameters())
check("model created", n_params > 0, f"{n_params:,} params")
check("router exists", hasattr(model, "moe_router"))
check("compartments exist", hasattr(model, "brainstem"))

lm = HumGPTForCausalLM(cfg)
check("LM created", lm is not None, f"{sum(pm.numel() for pm in lm.parameters()):,} params")

# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: Tokenizer Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 2: Tokenizer pipeline")
try:
    tokenizer = InterrogativeTokenizer()
    text = "The cat sat on the mat in London yesterday."
    enc = tokenizer.encode_interrogative(text)
    check("tokenizer created", enc is not None)
    check("axis_ids produced", len(enc.axis_ids) > 0, f"{len(enc.axis_ids)} tokens")
    check("confidence mask", len(enc.confidence_mask) > 0)
    check("axis distribution", len(set(enc.axis_names)) >= 3, f"axes: {set(enc.axis_names)}")
except Exception as e:
    check("tokenizer", False, str(e))
    tokenizer = None

# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Forward Pass
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 3: Forward pass")
B, T = 2, 16
input_ids = torch.randint(0, cfg.vocab_size, (B, T))
axis_ids = torch.randint(0, 7, (B, T))

with tracker.timed_block("forward_pass"):
    output = model(input_ids, axis_ids=axis_ids)

check("forward shape", output.last_hidden_state.shape == torch.Size([B, T, cfg.hidden_size]),
      f"got {list(output.last_hidden_state.shape)}")
check("gate snapshot", "total_tokens" in model._last_gate_snapshot,
      str(model._last_gate_snapshot))
check("aux loss", model._last_aux_loss is not None,
      f"{model._last_aux_loss.item():.6f}")

# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: Loss Computation
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 4: Loss computation")
labels = torch.randint(0, cfg.vocab_size, (B, T))
out_lm = lm(input_ids, axis_ids=axis_ids, labels=labels)
loss = out_lm.loss
check("loss computed", loss is not None and not torch.isnan(loss),
      f"loss={loss.item():.4f}")
check("loss is finite", torch.isfinite(loss).item())

# ═══════════════════════════════════════════════════════════════════════════════
# Step 5: Backward Pass
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 5: Backward pass")
try:
    loss.backward()
    grad_norms = []
    for name, param in lm.named_parameters():
        if param.grad is not None:
            grad_norms.append(param.grad.norm().item())
    check("gradients computed", len(grad_norms) > 0, f"{len(grad_norms)} params with grads")
    max_grad = max(grad_norms) if grad_norms else 0
    check("gradients finite", all(torch.isfinite(torch.tensor(g)).item() for g in grad_norms),
          f"max grad norm={max_grad:.4f}")
except Exception as e:
    check("backward pass", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Step 6: Optimizer Step
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 6: Optimizer step")
try:
    optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-4)
    optimizer.zero_grad()
    out_lm = lm(input_ids, axis_ids=axis_ids, labels=labels)
    out_lm.loss.backward()
    pre_params = sum(pm.norm().item() for pm in lm.parameters())
    optimizer.step()
    post_params = sum(pm.norm().item() for pm in lm.parameters())
    check("optimizer step", pre_params != post_params,
          f"param delta={abs(post_params - pre_params):.6f}")
except Exception as e:
    check("optimizer", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Step 7: Training Loop (10 steps)
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 7: 10-step training loop")
losses = []
gate_snapshots = []
try:
    for step in range(10):
        batch_input = torch.randint(0, cfg.vocab_size, (B, T))
        batch_axis = torch.randint(0, 7, (B, T))
        batch_labels = torch.randint(0, cfg.vocab_size, (B, T))

        optimizer.zero_grad()
        out = lm(batch_input, axis_ids=batch_axis, labels=batch_labels)
        out.loss.backward()
        optimizer.step()

        losses.append(out.loss.item())
        gate_snapshots.append(dict(model._last_gate_snapshot))
        tracker.record_tokens(B * T, step=step)
        tracker.record_step(step, loss=out.loss.item())

    check("10 steps completed", len(losses) == 10)
    check("losses finite", all(torch.isfinite(torch.tensor(l)).item() for l in losses))
    logger.info(f"    Loss range: {min(losses):.4f} → {max(losses):.4f}")
except Exception as e:
    check("training loop", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Step 8: Logging Output
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 8: Logging")
try:
    json_path = tracker.to_json()
    check("runtime log written", json_path.exists(), str(json_path))
    with open(json_path) as f:
        log_data = json.load(f)
    check("log has summary", "summary" in log_data)
    check("log has events", len(log_data.get("events", [])) > 0,
          f"{len(log_data.get('events', []))} events")
    check("tokens tracked", tracker.total_tokens > 0,
          f"{tracker.total_tokens} tokens, {tracker.tokens_per_second:.0f} tok/s")
except Exception as e:
    check("logging", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Step 9: Save/Load Round-Trip
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 9: Save/Load round-trip")
try:
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        loaded = HumGPTModel.from_pretrained(d)
        check("model saved", Path(d, "config.json").exists())
        check("model loaded", loaded is not None)

        # Verify forward pass works on loaded model (functional check)
        test_out = loaded(torch.randint(0, cfg.vocab_size, (1, 8)))
        check("loaded model forward works", test_out.last_hidden_state is not None,
              str(list(test_out.last_hidden_state.shape)))
except Exception as e:
    check("save/load", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Step 10: Generate
# ═══════════════════════════════════════════════════════════════════════════════

logger.info("Step 10: Generate")
try:
    prompt = torch.randint(0, cfg.vocab_size, (1, 4))
    gen = lm.generate(prompt, max_new_tokens=8, do_sample=True)
    check("generation shape", gen.shape[1] > prompt.shape[1],
          f"prompt={list(prompt.shape)} → generated={list(gen.shape)}")
    check("generation dtype", gen.dtype == torch.long)
except Exception as e:
    check("generate", False, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
# Save run record for future estimation
# ═══════════════════════════════════════════════════════════════════════════════

record = RunRecord(
    model_params=n_params,
    dataset_tokens=tracker.total_tokens,
    batch_size=B * T,
    max_steps=10,
    elapsed_seconds=tracker.elapsed,
    tokens_per_second=tracker.tokens_per_second,
    peak_memory_mb=tracker.summary().get("peak_memory_mb", 0) or 511.0,
    device="cpu",
    loss_start=losses[0] if losses else None,
    loss_end=losses[-1] if losses else None,
)
save_record(record)
logger.info(f"Run record saved to {LOG_DIR / 'run_records.jsonl'}")

# ── Show runtime estimate for a real training run ───────────────────────────
est = estimate_run(
    model_params=n_params,
    dataset_tokens=10_000_000,  # 10M token dataset
    batch_size=4,
    max_steps=2000,
    device="cpu",
)
logger.info("")
logger.info("Projected training run (10M tokens, batch=4, CPU):")
logger.info(f"  {est['tokens_per_second']:.0f} tok/s, {est['steps_per_second']:.3f} steps/s")
logger.info(f"  Estimated: {est['hours']}h (range: {est['hours_range']}h)")
logger.info(f"  Peak memory: {est['peak_memory_mb']:.0f} MB")

# ═══════════════════════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════════════════════

total = PASS + FAIL
logger.info("=" * 50)
logger.info(f"SMOKE TEST COMPLETE: {PASS}/{total} passed, {FAIL} failed")
logger.info(f"Model: {n_params:,} params")
logger.info(f"Throughput: {tracker.tokens_per_second:.0f} tok/s ({tracker.total_tokens} tokens in {tracker.elapsed:.1f}s)")
logger.info("=" * 50)

sys.exit(0 if FAIL == 0 else 1)
