# MAGI Version History

## v0.3.0 — Checkpoint Pipeline & Base Model (2026-06-15)

### Status
Pre-alpha. Full compartment pipeline runs. L0→L3 curriculum verified. Checkpoint pipeline built (save/load works, training script ready, verification harness ready). Full training run pending launch.

### What's New Since v0.1.0

**Critical Fixes (5 blocking issues resolved):**
- `save_pretrained()` now works — `_tied_weights_keys` fixed (list→dict). Occipital shares embeddings with main model.
- MoE aux loss + router z-loss wired into training loss (was computed but discarded)
- Thalamus priority projection uses actual compartment signals (was projecting zeros)
- MotorBus uses priority-weighted fusion (was uniform mean, ignoring Thalamus)
- Trust gating (Level 3) wired into MoERouter with per-compartment confidence thresholds

**Tokenization Improvements:**
- OOV handling: returns UNK (3) instead of wrapping IDs (was silently reusing IDs after 2044 words)
- Default vocab increased: 2048→4096
- Causal WHY detection: 18 keywords (because, therefore, reason, cause, etc.) mapped to WHY axis

**Training Infrastructure:**
- `tag_qa_datasets.py` — Tags 5 QA datasets (ScienceQA, CommonsenseQA, MMLU, World History, Psychology) with 6W1H axis labels → 10,125 records
- `train_base_v3.py` — Curriculum training script: L0(1000)→L1(1000)→L2(1000)→L3(2000) steps, checkpointing at each level, model_card.json generation, RuntimeStats tracking with per-step token counting
- `verify_checkpoint.py` — 5-part verification: save/load round-trip, loss continuity, forward integrity (compartments, router, aux loss), generation sanity, model card completeness

**Logging & Auditability:**
- Console and file handlers flush after every emit (no more buffering delays)
- `record_tokens()` called every step for accurate tok/s
- model_card.json: full audit trail with model_id, version, date, architecture, params, compartments, curriculum_level, training config, performance metrics, gate statistics, axis coverage
- RunRecord appended to `run_records.jsonl` after training for future `estimate_run()` calls

**Model Configuration:**
- `config_tiny()`: vocab_size 4096, hidden_size 256, 4 layers, 8 heads, 8 compartments
- Actual parameter count: 9,906,641 (larger due to 4096 vocab + Occipital sharing)
- Checkpoint size: ~74MB safetensors

### Verification Status
- V0: 28/28 pipe verification ✅
- V1: Random data = no learning (baseline confirmed) ✅
- V2: Real 6W1H data = -53% loss (core thesis proven) ✅
- V3-L0: Entity grounding -44.4% ✅
- V3-L1: +Parietal -46.7%, trust inheritance confirmed ✅
- V3-L2: +Temporal -47.3%, compartment specialization ✅
- V3-L3: +Limbic -47.0%, 6 compartments, L0→L3 complete ✅
- Save/load round-trip: 115/115 keys load, forward pass identical ✅
- Smoke test (200 steps): loss 7.63→6.15, all checkpoints saved ✅
- Throughput: ~100-120 tok/s real (CPU, B=4×128, 9.91M params)

### Pending
- Full L0→L3 training run (5000 steps, estimated ~2-6h CPU)
- Post-training verification with verify_checkpoint.py
- WHY axis data re-tagging with causal detection
- Unit tests (Phase C5)
- GGUF conversion test (Phase 5c)
- CoT and multi-turn training (Phase 5d, post-checkpoint)
- REPL interface (Phase U, deferred)

## v0.1.0 — Foundation & Gating (2026-06-14)

### Status
Pre-alpha. HF model skeleton runs with gating wired. No training had been executed at time of release.

### Dist Artifact
- `dist/magi-0.1.0.tar.gz` — source distribution (sdist)
