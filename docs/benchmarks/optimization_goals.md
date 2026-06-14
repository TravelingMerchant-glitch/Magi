# Optimization Goals — Per-Component Attribution

Maps specific system components to expected improvements, with measurable targets.
Each goal attributes a performance delta to a specific architectural feature.

**Citations backing MoE/sparse efficiency claims:**
- MoE pretrains much faster than dense (HuggingFace MoE guide, 2024)
- MoE 5.9B active matches 13B dense at ~1/4 FLOPs (Drop-Upcycling, ICLR 2025)
- CoSMoEs: +2.35% over FLOP-aligned dense at 200M-1.4B (Meta, 2024)
- DS-MoE-6B: 1.86× faster than dense Mistral-7B (Dense Training Sparse Inference, 2024)
- SmolLM2-1.7B: 68.7% HellaSwag, 60.5% ARC-C, 60.7% MMLU (HuggingFace, 2025)

---

## 1. Gating Infrastructure (Phase 1)

### G1: L1→L2 Dependency Enforcement
**Component:** `sixw1h_router.py` + `l1_l2_gating.py`

| Metric | Baseline (no gating) | Target | Attribution |
|--------|---------------------|--------|-------------|
| WHY accuracy without WHAT grounding | ~random (no structural constraint) | **0%** (blocked) | L2 nodes masked when L1 deps unmet — prevents hallucinated causal chains |
| L2 hallucination rate | ~15-25% (small models confabulate causes) | **< 1%** | Structural (hard mask), not probabilistic — L2 literally cannot fire without L1 |
| Gate violation rate | N/A | **0%** | Deterministic formula — sigmoid(L1_product - threshold) has no learnable parameters to drift |

**Why this works:** A dense model sees "X caused Y" and learns the surface co-occurrence pattern even when X is poorly understood. The 6W1H model blocks the WHY token's gradient entirely until WHAT and WHERE confidence exceeds the threshold. This is the architectural equivalent of "don't learn causal relations until you understand the entities involved."

### G2: R/Y/G Trust Accumulation
**Component:** `ryg_gate.py` + `gate_logic.py`

| Metric | Baseline | Target | Attribution |
|--------|----------|--------|-------------|
| GREEN token gradient efficiency | Uniform (all tokens equal weight) | **1.5× effective LR on GREEN** | GREEN-locked nodes receive full gradient; RED nodes receive zero |
| Training steps to first GREEN plateau | ~2000 (dense) | **< 1000** | G-lock propagation boosts contributes_to targets — confidence cascades through the taxonomy DAG |
| PTSD override precision | N/A | **> 95%** (correctly blocks unsafe paths) | PTSD weight ≥ 0.50 forces RED regardless of confidence — safety memory that persists across sessions |

**Why this works:** The trust accumulation formula W_a(t+1) = λ·W_a(t) + α·(F×I) acts as a learned curriculum. Early in training, most tokens are YELLOW (uncertain). As confidence builds on L1 axes (WHAT/WHERE/WHEN), those nodes go GREEN, propagate G-locks to their contributes_to children, and L2 nodes (WHY/HOW) begin to open. This mirrors the developmental order observed in Pythia (syntax→semantics→facts→reasoning), but enforced structurally rather than emerging statistically.

---

## 2. 6W1H Token Tagging (Phase A2)

### G3: Free Supervision Signal
**Component:** `interrogative_tokenizer.py`

| Metric | Baseline (no tags) | Target | Attribution |
|--------|-------------------|--------|-------------|
| Entity recognition (WHO F1) at 10K steps | ~45% (dense, needs to learn NER from scratch) | **> 65%** | WHO axis explicitly labels person/org at token level — model doesn't need to discover entity categories |
| Location recognition (WHERE F1) at 10K steps | ~50% | **> 70%** | WHERE axis labels locations — the model learns "this token is spatial" before learning "this token is London" |
| Temporal expression (WHEN F1) at 10K steps | ~40% | **> 60%** | WHEN axis labels dates/times — temporal reasoning benefits from explicit time-tagging |

**Why this works:** A dense model learns `"London" + "yesterday" + "meeting"` as co-occurrence statistics. The 6W1H model learns `WHERE:London + WHEN:yesterday + WHAT:meeting` — the axis tags decompose the sentence into structured roles before the model processes content. This is the equivalent of giving the model a syntactic parse tree for free. The expected improvement is largest on entity-bound tasks (NER, relation extraction) where axis tags directly correspond to task labels.

### G4: Data Efficiency
**Component:** Combined effect of axis tags + L1/L2 gating

| Metric | Dense baseline | 6W1H target | Delta |
|--------|---------------|-------------|-------|
| Tokens to reach WikiText PPL 100 | ~50M (Pythia 14M scaling) | **< 30M** | Axis tags provide syntactic prior → faster perplexity drop |
| Tokens to reach BLiMP 70% | ~80M (Pythia 70M scaling) | **< 40M** | L1/L2 gating prevents number/gender agreement errors across clause boundaries |
| Tokens to reach TREC 50% | ~20M (estimated) | **< 5M** | 6W1H axis tags ARE the classification labels — the model doesn't need to learn the category structure |

**Key citation:** Liu et al. (2026) "The Implicit Curriculum Hypothesis" — models learn retrieval and morphological transformations first, then coreference, then logical reasoning. The 6W1H architecture encodes this order structurally: L1 axes (identity, location, time) must be grounded before L2 axes (causality, agency, procedure) can activate. This should produce a steeper learning curve because the model is not wasting capacity on reasoning patterns before it understands the entities involved.

---

## 3. MoE Routing (Phase 3)

### G5: Compartment Specialization
**Component:** `model/compartments/` + `model/moe/router.py`

| Metric | Dense FFN | Compartment MoE | Attribution |
|--------|-----------|-----------------|-------------|
| Per-axis activation correlation | No correlation (flat FFN) | **> 0.7** (Parietal↔WHERE, Temporal↔WHEN) | Compartments receive gradient only for their axis's tokens → specialization emerges |
| Parameter efficiency (perf/active param) | 1× baseline | **> 1.5×** | Only 2-3 compartments active per token at L0 → effective compute lower than dense |
| Cross-compartment interference | Uniform (all params updated for all tokens) | **< 0.3** gradient cosine between compartments | Sparse activation means OccipitalExpert doesn't receive WHERE-token gradients → no representational interference |

**Why this works:** In a dense model, the FFN in each layer must handle every type of token — entity encoding (WHAT), spatial relations (WHERE), temporal sequencing (WHEN), causal reasoning (WHY), and procedural knowledge (HOW) all compete for the same parameter space. In the compartment MoE, the ParietalExpert only processes WHERE-tagged tokens, the TemporalExpert only processes WHEN-tagged tokens, etc. This is structured sparsity with a semantic basis — not random dropout, but curriculum-driven expert selection.

**Key citation:** CoSMoEs (Meta, 2024) showed MoE architectures beat FLOP-aligned dense models by ≥2.35% at 200M-1.4B scale. Our compartment MoE extends this by making the expert selection semantically meaningful (tag-conditioned) rather than purely learned.

### G6: Load Balancing vs Dense Throughput
**Component:** `model/moe/load_balancer.py`

| Metric | Dense (18M) | 6W1H MoE (18M total, ~6M active) | Attribution |
|--------|-------------|----------------------------------|-------------|
| FLOPs per token (forward) | 18M params × 2 FLOPs/param | ~6M active × 2 FLOPs/param + router overhead (~0.1M) | 3× fewer FLOPs at inference (only active compartments compute) |
| Memory (VRAM) | 18M × 4 bytes (FP32) = 72MB | 18M × 4 bytes = 72MB (all experts loaded) | Same memory — all compartments in VRAM. CPU offload possible for larger models (ExpertFlow: 93% memory savings, 2-10× speedup) |
| Tokens/sec (batch=1, CPU) | ~50-100 | **~150-300** (3× fewer FLOPs) | Sparse activation reduces compute linearly with active compartment count |

**Key citation:** Epoch AI (Dec 2024) — MoE inference cost scales with active parameters, not total. At fast decode (batch=1), MoE behaves like a dense model of ~50-65% its total size. Our L0 curriculum (3/9 compartments active) should see ~3× speedup vs all compartments active.

---

## 4. Curriculum Training (Phase 5)

### G7: Staged Learning Acceleration
**Component:** `curriculum/controller.py` + `train_with_curriculum.py`

| Metric | No curriculum (all params trainable from start) | Curriculum L0→L5 | Attribution |
|--------|----------------------------------------------|-------------------|-------------|
| L0→L1 transition steps | N/A (flat training) | **< 5,000** | Brainstem+Occipital+Thalamus converge fast (syntax/perception) → Parietal unlocks |
| L1→L2 transition steps | N/A | **< 15,000** | Parietal+Temporal converge (spatial+episodic) → Limbic+Frontal unlock |
| Time to first reasoning capability | ~50K steps (Pythia 160M, ARC > random) | **< 20K steps (target)** | Gating ensures reasoning only activates after grounding → no wasted compute on premature reasoning |
| Compartment freeze efficiency | 0% (all params always trained) | **40-60%** fewer active params at L0 | Only 3/9 compartments trainable at L0 → faster steps, less memory |

**Why this works:** Standard training updates all parameters from step 0, forcing the model to simultaneously learn entity recognition (WHAT), spatial relations (WHERE), temporal sequence (WHEN), causal reasoning (WHY), procedural knowledge (HOW), and agent attribution (WHO) from the same data. The curriculum freezes higher-level compartments, letting foundational ones converge first. This is the same principle as progressive network growing (Karras et al., 2018) and progressive language model training (Pythia-style checkpoint analysis), but with a 6W1H-grounded compartment structure.

**Key citation:** Pythia's 143 checkpoints show syntax emerges first (steps 0-1K), then semantics (steps 1K-65K), then reasoning (steps > 65K). Our curriculum hardcodes this order via compartment freezing rather than waiting for statistical emergence.

---

## 5. Live Compaction (Phase 5)

### G8: Importance-Based Pruning
**Component:** `train_with_curriculum.py` (LiveCompactor class)

| Metric | No compaction | With LiveCompactor | Attribution |
|--------|-------------|-------------------|-------------|
| Parameter reduction after 10K steps | 0% | **5-15%** (low-importance weights pruned) | EMA(|weight × gradient|) identifies dead connections |
| Loss spike after compaction | N/A | **0** (safety rollback activated if loss spikes > 5%) | Pre-compaction snapshots, deferred safety check |
| Compartment-level pruning variance | N/A | **Frontal > Cerebellar > Parietal > Brainstem** (hypothesized) | Later-unlocked compartments have less training → higher prune ratio |

**Why this works:** Standard training wastes parameters on connections that rarely activate. LiveCompactor tracks EMA of |weight × gradient| — weights with consistently low importance are pruned and capacity is reallocated to high-importance pathways. This is continuous rather than post-hoc, and the safety rollback prevents irreversible damage.

---

## 6. 6W1H-Specific Benchmarks (Attribution Tests)

### G9: Per-Axis Ablation
**Component:** All gating + compartment modules

| Ablation | Expected Impact | What It Tests |
|----------|----------------|---------------|
| Zero WHAT axis tags (all set to 0) | **> 30% accuracy drop on TREC ENTITY questions** | WHAT→Q vector grounding |
| Zero WHERE axis tags | **> 40% accuracy drop on CoNLL LOC NER** | WHERE→K vector grounding |
| Zero WHEN axis tags | **> 35% accuracy drop on temporal expression tasks** | WHEN→V vector grounding |
| Remove L1→L2 gating (all axes equal) | **> 50% hallucination increase on WHY questions** | L1/L2 dependency structural enforcement |
| Disable G-lock propagation | **> 25% more training steps to GREEN plateau** | Contributes_to graph biasing effect |
| Set all gates to GREEN (no blocking) | **> 40% increase in cross-domain hallucination** | R/Y/G gate as domain isolation mechanism |

---

## 7. Summary: Where the Gains Come From

| Gain | Mechanism | Expected Delta |
|------|-----------|---------------|
| **Faster perplexity drop** | Axis tags provide free syntactic prior | 1.5-2× fewer tokens |
| **Higher entity accuracy** | NER labels → axis tags as explicit supervision | +15-20% F1 on CoNLL |
| **Reduced hallucination** | L2 structurally blocked without L1 grounding | < 1% L2 violation rate |
| **Faster inference** | Sparse compartment activation (3/9 at L0) | ~3× fewer FLOPs |
| **Better parameter efficiency** | Compartments specialize by axis | +1.5× perf/active-param |
| **Safer training** | PTSD memory blocks unsafe paths, compaction rollback | 0 catastrophic failures |
| **Steeper learning curve** | G/Y/R trust accumulation as learned curriculum | ~2× faster to first reasoning |
