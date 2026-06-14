# MoE Compatibility Analysis — MAGI vs Existing Patterns

**What to borrow vs build custom for the 8-compartment brain MoE.**

---

## 1. Existing HF MoE Patterns

### 1a. Mixtral (`MixtralSparseMoeBlock`)

**How it works:** Each transformer layer replaces the single FFN with:
- Router (linear gate) → top-k selection → k expert FFNs → weighted sum
- Auxiliary load balancing loss: `N_experts * sum(f_i * P_i)`
- Experts are identical `(gate_proj, up_proj, down_proj)` FFN blocks

**What to borrow:** Load balancing aux loss formula. Proven, simple, widely tested.

**What NOT to borrow:** The expert-as-FFN pattern. MAGI compartments have different internal architectures (Brainstem does positional encoding, Parietal does cross-attention, Temporal does vector retrieval). They are not interchangeable FFNs — they can't be the same module type.

### 1b. DeepSeekMoE (`DeepseekMoE`)

**How it works:** Shared experts (always active) + routed experts (top-k selected). Group-aware top-k prevents expert collapse. Fine-grained expert segmentation.

**What to borrow:** Shared + routed expert distinction. In MAGI, Brainstem, Occipital, and Thalamus are "shared experts" (always active at every curriculum level). Parietal, Temporal, Limbic, Frontal, Cerebellar are "routed experts" (selected per token based on axis tag + curriculum level).

**What NOT to borrow:** Fine-grained expert segmentation (hundreds of tiny experts). MAGI has exactly 9 compartments — this is coarse-grained semantic routing, not load-balancing-optimized uniform routing.

### 1c. Qwen2MoE

**How it works:** Similar to Mixtral — FFN-level sparse MoE. Adds shared expert with separate normalization.

**Assessment:** No unique features to borrow. Same FFN-expert limitation as Mixtral.

---

## 2. MAGI's Custom MoE Architecture

### Why Custom?

MAGI compartments are full sub-networks with **different internal architectures**:

| Compartment | Architecture | What It Does |
|-------------|-------------|-------------|
| Brainstem | nn.Embedding + nn.Parameter | Positional encoding, temperature, circadian phase |
| Occipital | nn.Embedding + nn.Linear | Token→embedding, WHAT→Q projection |
| Thalamus | nn.Linear + nn.Parameter | Priority gating, homeostatic drives, doubt |
| Parietal | nn.MultiheadAttention + buffer | Cross-attention to taxonomy nodes, DAM masking |
| Temporal | buffer + nn.Linear + cosine similarity | Vector store retrieval, pattern matching |
| Limbic | nn.Linear(→3) | Valence/arousal/urgency projection |
| Frontal | nn.MultiheadAttention + gate_proj | Connectome-gated cross-compartment attention |
| Cerebellar | nn.Sequential MLP | Refinement/smoothing |
| MotorBus | nn.Linear fusion | Weighted sum of compartment outputs |

**You cannot replace LimbicExpert with a Mixtral FFN block.** The routing is not just "which weights to use" — it's "which architectural pathway is appropriate for this token's 6W1H axis."

### Routing: 3-Level Gating

```
Level 1 — Tag-Conditioned
  axis_ids [B,T] → which compartments are relevant for this token?
  L1 tokens (WHAT/WHERE/WHEN) → Occipital, Parietal, Temporal
  L2 tokens (WHY/WHO/HOW/WHICH) → Limbic, Frontal (+ L1 compartments)

Level 2 — Connectome Gating
  SC/FC matrices → which compartments communicate?
  Low-connectivity pairs (< 0.2) are masked

Level 3 — Trust Gating
  R/Y/G per-node state → which compartments have confidence?
  RED compartments are excluded
  G-locked compartments boost contributes_to targets
```

### Multi-Path Ensemble, Not Sparse Top-K

Every active compartment processes every token. The routing controls:
1. **Which compartments are active** (curriculum level)
2. **How outputs are fused** (ThalamicRelay priorities + MotorSignalBus fusion)

This is a **multi-path ensemble with gated fusion**, closer to a mixture-of-pathways than a mixture-of-experts. Mixtral's top-k selects which experts compute; our router selects which architectural pathway processes each token.

---

## 3. What to Borrow

| Component | Source | Rationale |
|-----------|--------|-----------|
| Load balancing aux loss | Mixtral `load_balancing_loss_func` | `N * sum(f_i * P_i)` — proven formula, directly applicable |
| Expert capacity factor | Mixtral | Capacity = (tokens/batch) × capacity_factor / n_experts |
| Router z-loss | DeepSeekMoE | Prevents router logits from growing unbounded |
| Group-aware top-k | DeepSeekMoE | Prevents expert collapse — relevant for curriculum-gated expert registry |

---

## 4. What to Build Custom

| Component | Why Custom |
|-----------|-----------|
| Compartment base class | Compartments are heterogeneous — need `BaseCompartment` ABC with `compartment_id`, `primary_axis`, `curriculum_level` |
| Tag-conditioned routing | No existing MoE routes by semantic tag (WHAT/WHERE/etc.). Custom `tag_to_compartment_mask()` |
| Connectome gating | SC/FC matrices with learnable bias — unique to MAGI. Custom `ConnectomeAttention` |
| Trust-gated routing | R/Y/G state per node influences compartment selection — no equivalent in existing MoE |
| Curriculum-gated expert registry | Compartments unlock at specific developmental levels — custom `ExpertRegistry` |
| MotorSignalBus fusion | Weighted sum with limbic urgency modulation — custom fusion, not standard MoE weighted combine |

---

## 5. Recommendation

**ADR-005: Custom multi-path ensemble with borrowed Mixtral aux loss.**

- Use Mixtral's aux loss formula for load balancing
- Use DeepSeekMoE's shared+routed expert distinction
- Build custom router (3-level: tag → connectome → trust)
- Build custom compartment base class with curriculum-gated registry
- Build custom MotorSignalBus fusion

This gives us the proven training stability of Mixtral/DeepSeekMoE while preserving the heterogeneous compartment architecture that is the core innovation of HUM-GPT.

---

## 6. Implementation Order

1. **Phase 3a:** `BaseCompartment` ABC + `ExpertRegistry` (curriculum-gated)
2. **Phase 3b:** `MoERouter` (3-level gating) + `LoadBalancer` (Mixtral aux loss)
3. **Phase 3c:** Wire compartments into `HumGPTLayer` (replace placeholder FFN)
4. **Phase 3d:** `MotorSignalBus` fusion + `ThalamicRelay` priority weighting
5. **Phase 3e:** Integration test: all 8 compartments, router, load balancer, fusion → end-to-end forward pass
