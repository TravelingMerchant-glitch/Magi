# C2: Induction Head Circuitry

**Priority:** MEDIUM
**Source claim:** `docs/6w1h_trust_engine.md` — "recursive feedback (X_new = X_old + §) produces cognitive emergence: induction head circuitry"
**Reference:** Olsson et al. (2022) "In-context Learning and Induction Heads" (arXiv:2209.11895)

---

## 1. What This Is

Induction heads are a specific attention pattern discovered in transformer models:
a previous token head attends to a token, and an induction head attends to the
*next* token after the previous token head's target. This implements the primitive
operation: "if pattern A preceded pattern B before, attend to where A appears now
and predict that B will follow."

In MAGI, the recursive feedback loop (§ → X_new) is hypothesized to naturally
produce induction head circuitry because:
1. Each forward pass updates the residual stream with the transformation output (§)
2. The next forward pass sees X_new = X_old + § as its "constant" identity
3. This creates a natural "previous state → current state" attention pattern
4. Which is exactly what induction heads implement

---

## 2. Mechanistic Hypothesis

### 2.1 Standard Induction Head Formation (Olsson et al., 2022)

In standard transformers, induction heads form around step 1,000 of training:
- A "previous token head" in an earlier layer attends to the previous occurrence
- An "induction head" in a later layer attends to the token *after* the previous
  token head's target, using the previous token head's output as its query

This requires the model to learn to compose attention patterns across layers —
a complex learned behavior that emerges statistically.

### 2.2 MAGI's Proposed Mechanism

In MAGI, the 6W1H state machine provides a structural shortcut:
- `Constant:0 (WHAT/WHO) → X`: the current identity state
- `Transformation:i (HOW) → §`: the transformation applied
- `Recursive: § → X_new`: the updated identity

The induction head operation is:
1. Previous token head: "what was the previous state X_old?"
   → This is naturally encoded in the WHEN axis (temporal sequencing)
2. Induction head: "what followed X_old last time?"
   → This is the § transformation from the previous cycle
3. Prediction: "if X is similar to X_old, then § is likely to follow"
   → This is the HOW axis (procedural/transformational knowledge)

**The hypothesis:** MAGI should form induction heads faster than standard transformers
because the 6W1H structure provides explicit temporal (WHEN) and transformational (HOW)
representations that standard models must discover from co-occurrence statistics.

---

## 3. Testable Predictions

### 3.1 Faster Induction Head Formation
- **Prediction:** MAGI's attention patterns should show induction head structure
  earlier in training than an equivalent dense model
- **Measurement:** Log attention patterns every 100 steps, check for the induction
  head pattern (K-composition between previous token head and induction head)
- **Expected:** Induction head pattern detectable by step 500 (vs ~1,000 in standard)

### 3.2 Axis-Specific Induction
- **Prediction:** WHEN-tagged tokens should develop induction head patterns before
  WHAT-tagged tokens (temporal sequencing is the substrate for induction)
- **Measurement:** Per-axis attention pattern analysis
- **Expected:** WHEN-axis heads show induction patterns first, followed by HOW-axis

### 3.3 Recursive Feedback Amplification
- **Prediction:** The strength of induction head patterns should increase with
  the number of recursive feedback cycles (more § → X_new iterations = stronger induction)
- **Measurement:** Correlation between cycle depth and induction head attention weight
- **Expected:** Positive correlation — deeper recursion = stronger induction

---

## 4. Integration Points

### 4.1 With DeterministicStateEngine
The state engine implements the recursive feedback: `X_new = X_old + §`.
This is the architectural substrate for induction head formation.
Each state transition produces a `(X_old, §, X_new)` triple that induction heads
can learn to predict.

### 4.2 With Activation Trail
Induction head formation can be tracked via the activation trail:
- `trail.who.parent_trail_id` traces the recursive feedback chain
- `trail.when.cycle_state` records which cycle produced each activation
- `trail.how.residual_contribution` measures the magnitude of §

### 4.3 With Attention Pattern Analysis
```
def detect_induction_heads(attention_weights, layer_idx):
    # Check for K-composition: does layer L's key projection
    # compose with layer L-1's value projection?
    ...
```

---

## 5. Current Implementation Status

**Not implemented.** This is a mechanistic hypothesis. Components that exist:
- `DeterministicStateEngine`: implements X→Y→Z→§→X' recursion (prototype)
- `InterrogativeAttention`: per-axis Q/K/V biases — enables axis-specific analysis
- `ActivationTrail`: per-token tracing — can track induction patterns
- No attention pattern analysis tools exist yet

---

## 6. Open Questions

1. **How to measure induction head formation automatically?** Need an analysis tool that
   computes K-composition between layers from saved attention weights.
2. **Does the 6W1H structure actually accelerate induction?** This is the core empirical
   question. Requires training + analysis.
3. **Is induction head formation necessary for reasoning?** Olsson et al. show correlation,
   not causation. MAGI could test this by ablating the recursive feedback.
4. **Can we design the architecture to guarantee induction head formation?** Rather than
   waiting for emergence, could we hardcode the induction pattern?
