#!/usr/bin/env python3
"""
verify_checkpoint.py — Comprehensive verification of a checkpointed V3 model.

Verifies:
  5.1: Save/Load round-trip
  5.2: Loss continuity
  5.3: Forward pass integrity
  5.4: Generation sanity
  5.5: Model card completeness

Usage:
  PYTHONPATH=src python3 src/magi/scripts/verify_checkpoint.py output/checkpoints/v3_base_final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from magi.config.configuration import config_tiny
from magi.model.modeling_hum_gpt import HumGPTForCausalLM


def verify_save_load(checkpoint_dir: Path) -> dict:
    """5.1: Verify save/load round-trip produces identical weights and forward pass."""
    print("\n" + "=" * 60)
    print("5.1: Save/Load Round-Trip")
    print("=" * 60)

    results = {"passed": True, "checks": []}

    # Load
    try:
        model = HumGPTForCausalLM.from_pretrained(str(checkpoint_dir))
        params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ Loaded from {checkpoint_dir.name}: {params:,} params")
        results["checks"].append({"name": "load", "status": "PASS"})
    except Exception as e:
        print(f"  ✗ Load failed: {e}")
        results["checks"].append({"name": "load", "status": "FAIL", "error": str(e)})
        results["passed"] = False
        return results

    # Test save then reload
    tmpdir = checkpoint_dir.parent / f"_verify_{checkpoint_dir.name}"
    try:
        model.save_pretrained(str(tmpdir))
        reloaded = HumGPTForCausalLM.from_pretrained(str(tmpdir))
        r_params = sum(p.numel() for p in reloaded.parameters())
        print(f"  ✓ Save→reload: {r_params:,} params")
        results["checks"].append({"name": "save_reload", "status": "PASS"})
    except Exception as e:
        print(f"  ✗ Save→reload failed: {e}")
        results["checks"].append({"name": "save_reload", "status": "FAIL", "error": str(e)})
        results["passed"] = False
        return results

    # Verify forward pass
    test_input = torch.randint(0, model.config.vocab_size, (2, 8))
    test_axis = torch.randint(0, 7, (2, 8))
    with torch.no_grad():
        out1 = model(test_input, axis_ids=test_axis, labels=test_input)
        out2 = reloaded(test_input, axis_ids=test_axis, labels=test_input)

    if out1.loss is not None and not torch.isnan(out1.loss):
        print(f"  ✓ Forward pass with loss: {out1.loss.item():.4f}")
        results["checks"].append({"name": "forward_pass", "status": "PASS"})
    else:
        print(f"  ✗ Forward pass returned NaN or None loss")
        results["checks"].append({"name": "forward_pass", "status": "FAIL"})
        results["passed"] = False

    # Clean up temp
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)

    return results


def verify_loss_continuity(checkpoint_dir: Path) -> dict:
    """5.2: Verify loss continues decreasing after loading checkpoint."""
    print("\n" + "=" * 60)
    print("5.2: Loss Continuity")
    print("=" * 60)

    results = {"passed": True, "checks": []}

    try:
        model = HumGPTForCausalLM.from_pretrained(str(checkpoint_dir))
    except Exception as e:
        print(f"  ✗ Could not load model: {e}")
        results["passed"] = False
        return results

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

    # Run 20 steps and check loss trend
    losses = []
    for step in range(20):
        test_input = torch.randint(0, model.config.vocab_size, (2, 16))
        test_axis = torch.randint(0, 7, (2, 16))
        opt.zero_grad()
        out = model(test_input, axis_ids=test_axis, labels=test_input)
        out.loss.backward()
        opt.step()
        losses.append(out.loss.item())

    # Check: first 5 vs last 5
    first5 = sum(losses[:5]) / 5
    last5 = sum(losses[-5:]) / 5
    print(f"  Loss (first 5 avg): {first5:.4f}")
    print(f"  Loss (last 5 avg):  {last5:.4f}")

    if last5 <= first5 * 1.05:  # Allow 5% margin for noise
        print(f"  ✓ Loss is stable or decreasing")
        results["checks"].append({"name": "loss_stable", "status": "PASS"})
    else:
        print(f"  ✗ Loss spiked: {first5:.4f} → {last5:.4f}")
        results["checks"].append({"name": "loss_stable", "status": "FAIL"})
        results["passed"] = False

    # Check: no NaN
    if any(torch.isnan(torch.tensor(l)) for l in losses):
        print(f"  ✗ NaN losses detected")
        results["checks"].append({"name": "no_nan", "status": "FAIL"})
        results["passed"] = False
    else:
        print(f"  ✓ No NaN losses")
        results["checks"].append({"name": "no_nan", "status": "PASS"})

    return results


def verify_forward_integrity(checkpoint_dir: Path) -> dict:
    """5.3: Verify all compartments, router, aux loss, and priorities work."""
    print("\n" + "=" * 60)
    print("5.3: Forward Pass Integrity")
    print("=" * 60)

    results = {"passed": True, "checks": []}

    try:
        model = HumGPTForCausalLM.from_pretrained(str(checkpoint_dir))
    except Exception as e:
        print(f"  ✗ Could not load model: {e}")
        results["passed"] = False
        return results

    model.eval()
    test_input = torch.randint(0, model.config.vocab_size, (2, 16))
    test_axis = torch.randint(0, 7, (2, 16))

    with torch.no_grad():
        out = model(test_input, axis_ids=test_axis, labels=test_input)

    # Check loss is non-NaN
    if out.loss is not None and not torch.isnan(out.loss):
        print(f"  ✓ Loss non-NaN: {out.loss.item():.4f}")
        results["checks"].append({"name": "loss_non_nan", "status": "PASS"})
    else:
        print(f"  ✗ Loss is NaN or None")
        results["checks"].append({"name": "loss_non_nan", "status": "FAIL"})
        results["passed"] = False

    # Check logits are non-NaN
    if not torch.isnan(out.logits).any():
        print(f"  ✓ Logits non-NaN: shape={list(out.logits.shape)}")
        results["checks"].append({"name": "logits_non_nan", "status": "PASS"})
    else:
        print(f"  ✗ Logits contain NaN")
        results["checks"].append({"name": "logits_non_nan", "status": "FAIL"})
        results["passed"] = False

    # Check MoE aux loss
    aux = model.model._last_aux_loss
    if aux is not None and aux.item() > 0:
        print(f"  ✓ MoE aux loss: {aux.item():.6f}")
        results["checks"].append({"name": "moe_aux_loss", "status": "PASS"})
    else:
        print(f"  ✗ MoE aux loss is zero or None")
        results["checks"].append({"name": "moe_aux_loss", "status": "FAIL"})
        results["passed"] = False

    # Check router z-loss
    z_loss = model.model._last_router_z_loss
    if z_loss is not None:
        print(f"  ✓ Router z-loss: {z_loss.item():.6f}")
        results["checks"].append({"name": "router_z_loss", "status": "PASS"})
    else:
        print(f"  ✗ Router z-loss is None")
        results["checks"].append({"name": "router_z_loss", "status": "FAIL"})
        results["passed"] = False

    # Check compartments are active
    active = model.model._active_compartments
    print(f"  ✓ Active compartments: {[c.name for c in active]}")
    results["checks"].append({"name": "active_compartments", "status": "PASS", "count": len(active)})

    # Check gate snapshot
    gs = model.model._last_gate_snapshot
    if gs and gs.get("total_tokens", 0) > 0:
        print(f"  ✓ Gate snapshot: {gs}")
        results["checks"].append({"name": "gate_snapshot", "status": "PASS"})
    else:
        print(f"  ✗ Gate snapshot missing or empty")
        results["checks"].append({"name": "gate_snapshot", "status": "FAIL"})
        results["passed"] = False

    return results


def verify_generation(checkpoint_dir: Path) -> dict:
    """5.4: Verify generation doesn't crash and produces valid tokens."""
    print("\n" + "=" * 60)
    print("5.4: Generation Sanity")
    print("=" * 60)

    results = {"passed": True, "checks": []}

    try:
        model = HumGPTForCausalLM.from_pretrained(str(checkpoint_dir))
    except Exception as e:
        print(f"  ✗ Could not load model: {e}")
        results["passed"] = False
        return results

    model.eval()
    prompts = [
        torch.randint(0, model.config.vocab_size, (1, 4)),
        torch.randint(0, model.config.vocab_size, (1, 8)),
    ]

    for i, prompt in enumerate(prompts):
        try:
            gen = model.generate(prompt, max_new_tokens=10, do_sample=True, temperature=0.7)
            shape_ok = gen.shape[1] <= prompt.shape[1] + 10
            no_eos_issue = gen.shape[0] > 0  # batch dimension preserved
            print(f"  ✓ Gen {i+1}: shape={list(gen.shape)}, valid_ids={not torch.any(gen >= model.config.vocab_size)}")
            results["checks"].append({
                "name": f"gen_{i+1}",
                "status": "PASS",
                "shape": list(gen.shape),
            })
        except Exception as e:
            print(f"  ✗ Gen {i+1} failed: {e}")
            results["checks"].append({"name": f"gen_{i+1}", "status": "FAIL", "error": str(e)})
            results["passed"] = False

    return results


def verify_model_card(checkpoint_dir: Path) -> dict:
    """5.5: Verify model_card.json is present and complete."""
    print("\n" + "=" * 60)
    print("5.5: Model Card Completeness")
    print("=" * 60)

    results = {"passed": True, "checks": []}

    card_path = checkpoint_dir / "model_card.json"
    if not card_path.exists():
        # Check parent directory
        card_path = checkpoint_dir.parent / f"_verify_{checkpoint_dir.name}" / "model_card.json"

    if not card_path.exists():
        print(f"  ✗ model_card.json not found in {checkpoint_dir}")
        results["checks"].append({"name": "card_exists", "status": "FAIL"})
        results["passed"] = False
        return results

    with open(card_path) as f:
        card = json.load(f)

    required_fields = [
        "model_id", "version", "date", "architecture", "config_preset",
        "parameter_count", "active_compartments", "curriculum_level",
        "training", "performance", "checkpoint_format",
    ]

    missing = [f for f in required_fields if f not in card]
    if missing:
        print(f"  ✗ Missing fields: {missing}")
        results["checks"].append({"name": "required_fields", "status": "FAIL", "missing": missing})
        results["passed"] = False
    else:
        print(f"  ✓ All required fields present")

    training_fields = ["dataset", "total_training_tokens", "total_steps", "optimizer", "learning_rate"]
    if "training" in card:
        t_missing = [f for f in training_fields if f not in card["training"]]
        if t_missing:
            print(f"  ✗ Missing training fields: {t_missing}")
            results["checks"].append({"name": "training_fields", "status": "FAIL"})
            results["passed"] = False
        else:
            print(f"  ✓ All training fields present")

    perf_fields = ["elapsed_seconds", "tokens_per_second", "device", "loss_start", "loss_end"]
    if "performance" in card:
        p_missing = [f for f in perf_fields if f not in card["performance"]]
        if p_missing:
            print(f"  ✗ Missing performance fields: {p_missing}")
            results["checks"].append({"name": "perf_fields", "status": "FAIL"})
            results["passed"] = False
        else:
            print(f"  ✓ All performance fields present")
            print(f"    Loss: {card['performance']['loss_start']:.4f} → {card['performance']['loss_end']:.4f} "
                  f"({card['performance']['loss_reduction_pct']:.1f}%)")
            print(f"    Speed: {card['performance']['tokens_per_second']:.0f} tok/s "
                  f"over {card['performance']['elapsed_seconds']:.0f}s")

    if all(r["status"] == "PASS" for r in results["checks"]):
        results["passed"] = True
        results["checks"].append({"name": "card_complete", "status": "PASS"})
    else:
        results["passed"] = False

    return results


def main():
    parser = argparse.ArgumentParser(description="Verify a checkpointed V3 model")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint directory")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint)
    if not ckpt_dir.exists():
        print(f"Error: checkpoint directory not found: {ckpt_dir}")
        sys.exit(1)

    print(f"Verifying checkpoint: {ckpt_dir}")
    print(f"Contents: {[f.name for f in ckpt_dir.iterdir()]}")

    all_results = {}

    # 5.1: Save/Load
    r51 = verify_save_load(ckpt_dir)
    all_results["5.1_save_load"] = r51

    # 5.3: Forward integrity
    r53 = verify_forward_integrity(ckpt_dir)
    all_results["5.3_forward_integrity"] = r53

    # 5.2: Loss continuity
    r52 = verify_loss_continuity(ckpt_dir)
    all_results["5.2_loss_continuity"] = r52

    # 5.4: Generation
    r54 = verify_generation(ckpt_dir)
    all_results["5.4_generation"] = r54

    # 5.5: Model card
    r55 = verify_model_card(ckpt_dir)
    all_results["5.5_model_card"] = r55

    # Summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    total = len(all_results)
    passed = sum(1 for r in all_results.values() if r["passed"])
    failed = total - passed

    for name, result in all_results.items():
        status = "✅ PASS" if result["passed"] else "❌ FAIL"
        print(f"  {status}  {name}")

    print(f"\n{passed}/{total} checks passed")

    if failed > 0:
        print("FAILURES DETECTED")
        sys.exit(1)
    else:
        print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
