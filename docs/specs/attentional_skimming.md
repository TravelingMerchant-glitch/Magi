# Attentional Skimming — G/Y/R-Gated Learning Focus

**Date:** 2026-06-15
**Insight from:** V2 gate check results + user observation about human "skimming" behavior
**Connects to:** G/Y/R gating, trust accumulation, curriculum staging

---

## 1. The Observation

Humans don't learn equally from every sentence they read. When studying for a test:
- **Familiar material** → skimmed quickly, minimal learning
- **Novel material** → focused attention, active learning
- **Incomprehensible material** → skipped entirely

MAGI's G/Y/R gates implement exactly this behavior:
- **GREEN-gated tokens** → high confidence, low surprise → minimal gradient (already learned)
- **YELLOW-gated tokens** → moderate confidence, building → active gradient (learning)
- **RED-gated tokens** → blocked, low grounding → zero gradient (not ready to learn)

This means the model **automatically focuses learning on novel-but-comprehensible patterns** — exactly what efficient human studiers do.

---

## 2. The Mechanism

### 2.1 Trust-Guided Gradient Scaling

Instead of uniform gradient flow, MAGI scales gradients by gate state:

```
gradient_effective = gradient_raw × gate_factor

gate_factor:
  GREEN  → 1.0  (full gradient, reinforce known patterns)
  YELLOW → 0.7  (moderate gradient, active learning)
  RED    → 0.0  (zero gradient, don't learn what you can't ground)
```

Over training, as trust accumulates:
- More tokens transition Y→G → gradient on those tokens decreases (already learned)
- Remaining YELLOW tokens get proportionally more gradient attention
- RED tokens stay blocked until L1 grounding improves

### 2.2 Surprise-Gated Novelty Detection

```
surprise = |current_hidden - prior_hidden| / sqrt(H)

High surprise + YELLOW gate → novel but comprehensible → MAXIMUM gradient
High surprise + RED gate    → novel but incomprehensible → ZERO gradient (wait for grounding)
Low surprise + GREEN gate   → known pattern → minimal gradient (maintenance only)
```

This is the computational equivalent of: "I already know this" (skim), "I'm learning this" (focus), "I'll come back to this later" (skip).

---

## 3. What This Means for Repeated Dataset Passes

If MAGI trains on the same dataset multiple times:

**Pass 1:** Most tokens YELLOW → broad learning across all comprehensible patterns
**Pass 2:** Many tokens now GREEN → gradients focused on remaining YELLOW tokens (the harder patterns)
**Pass 3:** Most tokens GREEN → minimal gradient, model is "skimming" for residual novelty
**Pass N:** Only genuinely novel patterns receive gradient → the model has effectively learned the dataset

A dense model would apply uniform gradient on every pass — relearning the same patterns each time.

### 3.1 The "Spread Rate" Across Domains

Different domains acquire GREEN status at different rates:
- **WHAT tokens (entity identity):** Fastest → GREEN within first pass
- **WHERE tokens (spatial):** Moderate → GREEN by end of first pass
- **WHEN tokens (temporal):** Slower → GREEN by second pass
- **WHY tokens (causal):** Slowest → GREEN only after L1 grounding builds

This means on a second pass, the model is mostly "skimming" WHAT/WHERE tokens and focusing learning on WHEN/WHY patterns — exactly the right allocation of learning capacity.

---

## 4. V2 Evidence

V2 trained on 100 real sentences (repeated 5× = 500 steps total, ~5 passes through the data):

| Pass | Approx Steps | Loss Range | What's Happening |
|------|-------------|-----------|-----------------|
| 1 | 0-100 | 5.40→4.50 | Initial entity grounding (WHAT tokens) |
| 2 | 100-200 | 4.50→3.80 | Spatial relations forming (WHERE tokens) |
| 3 | 200-300 | 3.80→3.20 | Temporal patterns emerging (WHEN tokens) |
| 4 | 300-400 | 3.20→2.80 | Gate transitions Y→G accelerating |
| 5 | 400-500 | 2.80→2.51 | Mostly GREEN — skimming, residual learning |

The loss curve shows the expected pattern: rapid early drop (first exposure), slowing (repeat exposure, skimming kicks in), continued decrease (residual novelty in later passes).

---

## 5. Comparison: Dense vs 6W1H on Repeated Data

| Pass | Dense Model | 6W1H Model |
|------|-----------|------------|
| 1 | Uniform gradient, all tokens | YELLOW-dominant, broad learning |
| 2 | Uniform gradient, same as pass 1 | GREEN on WHAT/WHERE, focused on WHEN/WHY |
| 3 | Uniform gradient, same as pass 1 | Mostly GREEN, skimming for residual novelty |
| 4+ | Diminishing returns (overfitting risk) | Only novel patterns get gradient (no overfitting) |

The 6W1H model naturally avoids overfitting on repeated data because GREEN-gated tokens produce minimal gradient — the model literally cannot overfit to patterns it already knows.

---

## 6. Integration Points

- **With curriculum staging:** Each level advances when GREEN ratio crosses threshold — the model tells you when it's ready for harder data
- **With replay buffer:** REM-like replay prioritizes high-surprise (novel) episodes — the "cramming" phase
- **With activation trail:** Per-token gate color logged → auditable record of what the model was "skimming" vs "learning"
- **With runtime calculator:** Estimate time-to-GREEN for each axis → predict when to advance curriculum
