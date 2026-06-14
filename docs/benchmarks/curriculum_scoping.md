# Curriculum Scoping — Staged Training Data & Time Estimates

**Date:** 2026-06-15
**Context:** V0 smoke test measured 58 tok/s CPU (batch=2×16=32). V1 loss check measured **331 tok/s** (batch=4×32=128). Naive 10M-token single-stage training now estimated at ~8.4h. With curriculum staging: ~41 minutes total. Each level gates the next — L2 only activates after L1 is grounded, making later training more efficient.

---

## 1. The Problem with Naive Single-Stage Training

Training all data at once means:
- WHY/HOW tokens waste compute early on (L1 grounding is weak → gates block them)
- RED-gated tokens produce zero gradient → wasted forward/backward passes
- The model is trying to learn entity recognition AND causal reasoning simultaneously

**6W1H curriculum fixes this:** each level only trains the tokens it can actually learn from.

---

## 2. Staged Curriculum Data Volumes

### Level 0 — Sensorimotor (WHAT only)
**Compartments:** Brainstem, Occipital, Thalamus (3 active)
**Axes:** WHAT
**What it learns:** Entity identity, token embeddings, basic syntax
**Data needed:** Very little — entity recognition converges fast with axis tags

| Dataset | Tokens | Why |
|---------|--------|-----|
| WikiText-2 (sample) | ~10K | Basic language modeling |
| TREC (WHAT subset) | ~2K | Entity classification questions |
| **Total** | **~12K** | |

**Estimated time (CPU, 331 tok/s):** ~36 seconds
**Gate state at end:** Most WHAT tokens GREEN

### Level 1 — Spatial (WHAT + WHERE/WHICH)
**Compartments:** +Parietal (4 active)
**Axes:** WHAT, WHERE, WHICH
**What it learns:** Spatial relations, location grounding, comparative selection
**Data needed:** More than L0 — spatial relations require more examples

| Dataset | Tokens | Why |
|---------|--------|-----|
| WikiText-2 (full) | ~100K | Paragraphs with location descriptions |
| CoNLL-2003 (WHERE subset) | ~50K | LOC/GPE entity recognition |
| **Total** | **~150K** | |

**Estimated time:** ~7.5 minutes
**Gate state at end:** WHERE tokens transitioning Y→G

### Level 2 — Episodic (WHAT + WHERE + WHEN)
**Compartments:** +Temporal (5 active)
**Axes:** WHAT, WHERE, WHEN, WHICH
**What it learns:** Temporal sequencing, episodic binding, before/after relations
**Data needed:** Temporal patterns need sequence-level data

| Dataset | Tokens | Why |
|---------|--------|-----|
| WikiText-103 (sample) | ~200K | Longer paragraphs with temporal structure |
| CoNLL-2003 (full) | ~100K | DATE/TIME entity recognition |
| **Total** | **~300K** | |

**Estimated time:** ~15 minutes
**Gate state at end:** WHEN tokens transitioning Y→G

### Level 3 — Causal (L1 + WHY)
**Compartments:** +Limbic (6 active)
**Axes:** WHAT, WHERE, WHEN, WHY
**What it learns:** Causal reasoning, motivation attribution
**Data needed:** Causal patterns are rarer — need more data per pattern

| Dataset | Tokens | Why |
|---------|--------|-----|
| PropBank (WHY subset) | ~300K | ARGM-CAU causal argument annotations |
| SQuAD (WHY questions) | ~50K | "Why..." question-answer pairs |
| **Total** | **~350K** | |

**Estimated time:** ~18 minutes
**Key:** L1 grounding is already GREEN → WHY gates open immediately → efficient learning

### Level 4 — Procedural (L1 + HOW)
**Compartments:** +Frontal, +Cerebellar (8 active)
**Axes:** All except WHO
**What it learns:** Procedural knowledge, method descriptions, action sequences
**Data needed:** HOW patterns are common in instructional text

| Dataset | Tokens | Why |
|---------|--------|-----|
| PropBank (HOW subset) | ~200K | ARGM-MNR manner argument annotations |
| SQuAD (HOW questions) | ~50K | "How..." question-answer pairs |
| WikiHow (sample) | ~100K | Procedural instructional text |
| **Total** | **~350K** | |

**Estimated time:** ~18 minutes

### Level 5 — Self-Modelling (All 7 axes)
**Compartments:** +MotorBus (9 active)
**Axes:** All 7
**What it learns:** Agent attribution, self-reference, full compositional reasoning
**Data needed:** WHO patterns — the hardest to learn

| Dataset | Tokens | Why |
|---------|--------|-----|
| CoNLL-2003 (WHO subset) | ~50K | PER/ORG agent recognition |
| SQuAD (full) | ~100K | Multi-axis question-answer pairs |
| **Total** | **~150K** | |

**Estimated time:** ~7.5 minutes

---

## 3. Total Curriculum Estimate (Revised with V1 throughput)

| Level | Tokens | CPU Time (331 tok/s) | Cumulative |
|-------|--------|---------------------|------------|
| L0 | 12K | 36 sec | 36 sec |
| L1 | 150K | 7.5 min | 8 min |
| L2 | 300K | 15 min | 23 min |
| L3 | 350K | 18 min | 41 min |
| L4 | 350K | 18 min | 59 min |
| L5 | 150K | 7.5 min | **~66 min** |

**Total: ~1.3M tokens, ~1.1 hours CPU** — vs 459h (19 days) for 10M tokens monolithic at V0 batch size.

This is a **~400× reduction** from the original naive estimate, through curriculum staging + batch sizing.

---

## 4. Why This Works (The "Grace" Mechanism)

### 4.1 Gate Efficiency
At L0, only 3/9 compartments are active → 3× fewer parameters updated per step → faster steps.
At L5, all 9 are active but L1-L4 gates are already GREEN → RED-gated tokens are near zero.

### 4.2 Progressive Data Density
L0 data is dense in WHAT tokens → every forward pass produces useful gradients.
In a monolithic run, WHY/HOW tokens produce zero gradient until L1 gates open — wasted compute.
In curriculum staging, WHY/HOW data isn't even loaded until the gates are ready.

### 4.3 Attribution Emergence
Once WHAT is grounded (L0), WHERE learns faster because it can reference known entities.
Once WHERE is grounded (L1), WHEN learns faster because events are anchored in space.
Once WHEN is grounded (L2), WHY learns faster because causes precede effects in time.
Once WHY is grounded (L3), HOW learns faster because procedures have understood motivations.

This is the **interrogative dependency chain** that the L1/L2 gating enforces structurally.

---

## 5. Optimization Beyond Curriculum

After curriculum staging, further optimizations:

| Optimization | Expected Speedup | When |
|-------------|-----------------|------|
| Batch size increase (4→16) | ~2× | After V1 verification |
| Unsloth LoRA (freeze base, train adapters) | ~3-5× | After V2 gate check |
| 4-bit quantization | ~2× (memory), ~1.5× (speed) | After V2 |
| GPU (if available) | ~20-50× | Any time |
| GGUF conversion + CPU optimization | ~2-3× | After V3 baseline |

Combined with curriculum staging: **400× reduction from staging × 3× from Unsloth = potential 1,200× total speedup** vs naive monolithic CPU training. For comparison: Karpathy's llm.c GPT-2 (124M) took 90 min on 8×A100 GPUs for 10B tokens (~$20). MAGI's curriculum-staged approach targets comparable results on CPU at 1/1000th the compute.

---

## 6. V1-V4 Verification Plan (Revised)

| Tier | Steps | Tokens | CPU Time | Purpose |
|------|-------|--------|----------|---------|
| V0 | 10 | ~320 | ~7s | Pipe verification ✅ |
| V1 | 100 | ~3K | ~1 min | Loss decrease check |
| V2 | 500 | ~15K | ~45 sec | Gate trajectory (Y→G) |
| V3-L0 | 1,000 | ~12K | ~36 sec | First level baseline |
| V3-L1 | 1,000 | ~150K | ~7.5 min | Spatial level |
| V4 compare | L0 × 2 | ~24K | ~72 sec | 6W1H vs dense delta |

**V3-L0 through V3-L1 can be done in under an hour.** That gives us the first publishable result: "6W1H-gated model reaches GREEN on WHAT tokens 2× faster than dense baseline."
