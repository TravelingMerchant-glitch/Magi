# C6: DPM Output Head Training Strategy

**Priority:** MEDIUM
**Source claim:** Multiple docs describe 3-mode D/P/M sampling but no formal training strategy
**Implementation:** `src/magi/model/output/dpm_head.py` (DPMOutputHead + DPMSampler exist)

---

## 1. What This Is

The DPM (Deterministic / Probabilistic / Morphological) output head selects one of
three sampling modes per token. The mode classifier is a learned 3-way softmax.
This spec defines how to train the mode classifier, balance mode usage, and assign
per-mode loss functions.

---

## 2. Mode Definitions

### D-Mode (Deterministic)
- **When:** Token has GREEN gate, high confidence, L1 axis
- **Behavior:** Argmax over logits (no sampling)
- **Loss:** Standard cross-entropy
- **Use case:** Entity tokens (WHAT/WHO), grounded locations (WHERE), known dates (WHEN)

### P-Mode (Probabilistic)
- **When:** Token has YELLOW gate or L2 axis
- **Behavior:** Temperature-scaled sampling with top-k/top-p
- **Loss:** Cross-entropy with label smoothing (ε=0.1)
- **Use case:** Causal tokens (WHY), procedural tokens (HOW), uncertain entities

### M-Mode (Morphological)
- **When:** Token has RED gate or requires shape/type verification
- **Behavior:** Validates output dimensionality and type constraints before emitting
- **Loss:** Cross-entropy + shape constraint penalty
- **Use case:** Safety-critical tokens, RED-gated tokens that must not hallucinate

---

## 3. Training Strategy

### 3.1 Mode Classifier Training

The mode classifier is a `Linear(H, 3)` that predicts which mode is appropriate.
Ground truth labels come from gate state:
- `GREEN + L1 axis → D-mode (label 0)`
- `YELLOW or L2 axis → P-mode (label 1)`
- `RED → M-mode (label 2)`

Mode classifier loss: `L_mode = CrossEntropy(mode_logits, mode_labels)`

The mode classifier learns to predict the appropriate mode from hidden state alone,
without needing explicit gate information at inference time.

### 3.2 Mode Balancing

Without balancing, the model may collapse to always using P-mode (safest, but slowest).
Auxiliary loss encourages balanced mode usage:

```
L_balance = Σ_i |usage_i - target_i|
```
where `usage_i` = fraction of tokens using mode i, `target = [0.15, 0.85, 0.0]`
(D-mode 15%, P-mode 85%, M-mode 0% in normal operation — M-mode only on RED).

### 3.3 Per-Mode Loss Weighting

Total loss:
```
L_total = L_lm + α * L_mode + β * L_balance + γ * L_m_constraint
```

Where:
- `L_lm` = standard language modeling loss
- `L_mode` = mode classifier cross-entropy
- `L_balance` = mode usage balance penalty
- `L_m_constraint` = shape/type violation penalty (M-mode only)
- α = 0.1, β = 0.01, γ = 0.5

### 3.4 Curriculum Interaction

Mode distribution changes with curriculum level:
- **L0 (WHAT/WHERE/WHEN):** D-mode dominant (~30%) — entities and locations are deterministic
- **L2 (WHY/HOW):** P-mode dominant (~95%) — causal and procedural reasoning is probabilistic
- **RED gates:** M-mode triggered — blocks output until grounding improves

The mode classifier should track this shift — as curriculum advances, its predictions
should shift from D-dominant toward P-dominant.

---

## 4. Integration Points

### 4.1 With Gate Logic
Gate state → mode label mapping:
```
def gate_to_mode_label(gate_color, axis):
    if gate_color == "RED":     return 2  # M-mode
    if axis in L1_AXES:         return 0  # D-mode
    if axis in L2_AXES:         return 1  # P-mode
    return 1  # default P
```

### 4.2 With Trust Updater
Trust weight influences temperature:
- High trust → lower temperature (more confident sampling)
- Low trust → higher temperature (more exploratory)
- `temperature = base_temp * (1.0 - trust_weight * 0.5)`

### 4.3 With Activation Trail
Each token's DPM mode choice is logged in the activation trail:
- `trail.how.dpm_mode` = "D", "P", or "M"
- `trail.why.gate_color` = gate that determined the mode

---

## 5. Current Implementation Status

- `DPMOutputHead`: projects hidden → logits + 3-way mode classifier — verified
- `DPMSampler`: D-mode (argmax), P-mode (temp + top-k/top-p), M-mode (same as P for now) — verified
- Mode classifier training: **not implemented** — ground truth labels not generated
- Mode balancing loss: **not implemented**
- Curriculum interaction: **not implemented**

---

## 6. Open Questions

1. **What does M-mode actually do differently from P-mode?** Currently both sample. M-mode should add shape/type validation — but what validation?
2. **How to handle the D→P→M transitions during training?** Sudden gate changes could destabilize the mode classifier.
3. **Should M-mode ever be used during training, or only inference?** Training with M-mode could teach the model to avoid RED-gated outputs.
4. **Label smoothing in P-mode?** ε=0.1 proposed — too high? Too low?
