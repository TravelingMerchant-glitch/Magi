# Per-Compartment Training — Trust Inheritance & Stabilization

**Date:** 2026-06-15
**Context:** V3-L0 confirmed L0 compartments converge on entity identity. V3-L1 adds ParietalExpert (WHERE).
**Key insight:** New compartments inherit R/Y/G trust from already-trained ones, focusing their learning on novel axis patterns.

---

## 1. The Problem

When a new compartment unlocks at curriculum level N+1, it starts with random weights.
The already-trained L0 compartments have GREEN-trusted entity representations.
If the new compartment is trained on all tokens uniformly, it wastes capacity re-learning
entity identity — something the L0 compartments already handle.

**What should happen:** The new compartment should focus on tokens matching its primary axis.
WHERE tokens for ParietalExpert. WHEN tokens for TemporalExpert. And it should TRUST
the entity representations from L0 compartments rather than trying to build its own.

---

## 2. Trust Inheritance Mechanism

When ParietalExpert unlocks at L1:

```
L0 compartments (already trained):
  Occipital: GREEN on WHAT tokens (entity identity)
  Brainstem: GREEN on positional encoding
  Thalamus:  GREEN on priority gating

Inheritance rule:
  ParietalExpert receives trust_vector from L0 compartments:
    trust_WHERE = min(trust_Occipital, trust_Thalamus)
  
  ParietalExpert's gate state on a token:
    IF token is WHERE-tagged AND L0_compartments are GREEN → Parietal is YELLOW (learning)
    IF token is WHERE-tagged AND L0_compartments are RED → Parietal is RED (not ready)
    IF token is WHAT-tagged → Parietal skips (Occipital handles this)
```

This means ParietalExpert only trains on WHERE-tagged tokens where L0 grounding is confident.
It doesn't waste capacity on WHAT tokens, and it doesn't try to learn spatial relations
when entity identity isn't yet established.

---

## 3. Per-Compartment Training Loop

```
for each batch:
    1. Forward pass with all active compartments
    2. For each active compartment:
       a. Filter tokens by primary axis
       b. Check L0 trust inheritance (if L2 compartment)
       c. Compute compartment-specific loss on filtered tokens
       d. Scale gradients by gate state (GREEN=1.0, YELLOW=0.7, RED=0.0)
    3. Backward pass — gradients only flow through active compartments
    4. Update compartment-specific trust weights
```

### 3.1 Compartment-Specific Loss

Instead of a single LM loss, each compartment gets a loss on tokens matching its axis:

```python
def compartment_loss(compartment, hidden_states, axis_ids, labels):
    # Filter to this compartment's axis tokens
    axis_mask = (axis_ids == compartment.primary_axis_index)
    if not axis_mask.any():
        return 0.0
    
    # Get compartment output
    comp_out = compartment(hidden_states)
    
    # Compute loss only on filtered tokens
    filtered_logits = lm_head(comp_out.hidden_states[axis_mask])
    filtered_labels = labels[axis_mask]
    loss = cross_entropy(filtered_logits, filtered_labels)
    
    # Scale by gate state
    gate_factor = comp_out.trust_signature.get("gate_factor", 1.0)
    return loss * gate_factor
```

### 3.2 Trust Inheritance Weights

| Unlocking Compartment | Inherits Trust From | Primary Axis Tokens |
|----------------------|-------------------|---------------------|
| Parietal (L1) | Occipital, Thalamus | WHERE, WHICH |
| Temporal (L1) | Brainstem, Occipital | WHEN |
| Limbic (L2) | Parietal, Occipital | WHY |
| Frontal (L3) | All L0-L2 | HOW |
| Cerebellar (L3) | MotorBus | HOW (refine) |
| MotorBus (L4) | All | HOW (execute) |

---

## 4. Expected Behavior

### 4.1 V3-L1 (Parietal Unlock)

When ParietalExpert joins at L1:
- L0 compartments continue processing all tokens (already GREEN on WHAT)
- ParietalExpert receives WHERE/WHICH tokens with inherited trust from L0
- Initial steps: Parietal is YELLOW on WHERE tokens → active learning
- After convergence: Parietal goes GREEN on familiar spatial patterns

**Expected loss curve:**
- Small spike when Parietal first activates (new random weights joining)
- Rapid recovery as Parietal learns WHERE patterns (fewer tokens, focused axis)
- Lower final loss than L0-only (model now understands spatial relations)

### 4.2 V3-L2 (Temporal Unlock)

When TemporalExpert joins:
- Inherits trust from Brainstem (temporal encoding) + Occipital (entity identity)
- Focuses on WHEN-tagged tokens
- Begins storing episodic patterns for replay

**Expected:** TemporalExpert should converge faster than Parietal because WHEN tokens are rarer → less data needed to learn the patterns.

---

## 5. R/Y/G Stabilization Around Novel Domains

The key mechanism for generalization:

1. **Known domain (e.g., biology definitions):** L0 compartments are GREEN → Parietal inherits GREEN trust → spatial relations learned quickly
2. **Novel domain (e.g., physics definitions):** L0 compartments are YELLOW (entity identity uncertain) → Parietal inherits YELLOW → cautiously learns spatial relations with lower gradient
3. **Incomprehensible domain (e.g., nonsensical text):** L0 compartments are RED → Parietal inherits RED → blocked entirely

This is the **stabilization mechanism**: new compartments don't need their own safety checks — they inherit the safety state from compartments that are already trusted. A novel domain that confuses the entity recognizer (Occipital) automatically makes the spatial reasoner (Parietal) more cautious.

---

## 6. Implementation Pathway

### 6.1 Phase 5b: Per-Compartment Loss
Modify `HumGPTModel.forward()` to return per-compartment hidden states.
Add `compartment_loss()` function to `CurriculumTrainer`.

### 6.2 Phase 5c: Trust Inheritance
Add `trust_vector` to `CompartmentOutput`.
Add `inherit_trust()` method to `BaseCompartment`.
Wire into `MoERouter` gate computation.

### 6.3 Phase 5d: Compartment-Specific Metrics
Track per-compartment loss, per-axis accuracy, gate transition rates.
Log to activation trail for audit.

---

## 7. V3-L0 Context

V3-L0 confirmed:
- 3 L0 compartments (Occipital, Brainstem, Thalamus) converge on entity identity
- Loss 7.68→2.57 (-44.4%) in 1,000 steps on WHAT-emphasized data
- L1 gate stable at 10.0, 0 RED tokens
- 200 tok/s on CPU

V3-L1 will test the trust inheritance hypothesis by unlocking ParietalExpert and measuring:
- Initial loss spike magnitude (how disruptive is adding a new compartment?)
- Recovery speed (how fast does Parietal converge on WHERE patterns?)
- Gate trajectory (does Parietal inherit GREEN from L0 compartments?)
- Final loss vs L0-only baseline
