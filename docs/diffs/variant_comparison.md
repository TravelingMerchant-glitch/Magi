# Variant Comparison — Preemptive Diffs

Documents the architectural differences between preserved variants and the canonical HUM-GPT model.
Used to plan adaptations and track what each variant contributes to the fusion design.

---

## 1. Variant Matrix

| Feature | taxonomy_gpt (v003) | brain_moe (src_000) | cognitive_bus (src_001) | hum_gpt (canonical target) |
|---------|---------------------|---------------------|------------------------|---------------------------|
| **Lineage** | Alpha-Tax Transformer | human_cognitive_template | dictgen signal bus | DeepSeek HUM-GPT fusion |
| **Date** | 2025-05 | 2025-05 | 2025-05 | 2026-05 (spec) |
| **Params** | ~18M (tiny) | ~25M (tiny) | N/A (no ML) | ~50M (tiny target) |
| **HF Compat** | No | No | No | **Yes** |
| **Torch Required** | Yes | Yes | No (optional) | Yes |

### Architecture

| Feature | taxonomy_gpt | brain_moe | cognitive_bus | hum_gpt |
|---------|-------------|-----------|---------------|---------|
| **Attention type** | Causal self-attn + taxonomy cross-attn | Multihead cross-attn to MAG nodes | Multihead cross-attn | Causal self-attn + taxonomy cross-attn |
| **Cross-attention target** | Frozen taxonomy HVs [N, 10000] | MAG node embeddings [N, H] | MAG node embeddings [N, H] | Frozen taxonomy HVs [N, 10000] |
| **Taxonomy injection** | axis_bias + gate_mask + contrib_bias | Domain Attribution Matrix (DAM) mask | DAM mask | axis_bias + gate_mask + contrib_bias + DAM |
| **Expert system** | None (single dense FFN) | 8 compartment experts | 8 compartment experts | 8 compartment MoE |
| **Routing** | SixW1HRouter (L1/L2 gating) | Connectome matrix (SC/FC) | Connectome (learned param) | 3-level: tag → connectome → trust |
| **Output** | Standard LM head | DPM-gated (D/P/M sampler) | DPM-gated (D/P/M sampler) | DPM-gated (D/P/M sampler) |
| **Memory** | None | TemporalExpert vector store | TemporalExpert vector store | Episodic store + Replay buffer |
| **Development** | None | ComplexityLevel gestation | Level-based unlocking | Curriculum controller L0→L5 |
| **Coaching** | RYGGate only | spaCy + self-coaching | Self-coaching via logits | G/Y/R coaching bus |
| **Signal bus** | None | None | 40 Hz, 8-state cycle | 40 Hz, 8-state cycle |
| **Consolidation** | None | None | None | Sleep/wake replay |
| **Differential mode** | None | None | None | PriorStore + SurpriseTracker |

### Gating

| Feature | taxonomy_gpt | brain_moe | cognitive_bus | hum_gpt |
|---------|-------------|-----------|---------------|---------|
| **Gate models** | RYGGate (per-node) | GYRGrade (per-signal) | none explicit | RYGGate + TrustEngine |
| **Gate granularity** | Per taxonomy node | Per coaching signal | — | Per node + per axis |
| **PTSD tracking** | Yes (ptsd_weight) | Yes (PTGap list) | No | Yes (PTSDTracker) |
| **G-lock propagation** | Yes (contributes_to) | No | No | Yes (contributes_to + inherits_from) |
| **Doubt escalation** | Yes (>0.5 → 2+ L1, >0.8 → block L2) | No | No | Yes (hierarchical) |

### Data Dependencies

| Dependency | taxonomy_gpt | brain_moe | cognitive_bus | hum_gpt |
|------------|-------------|-----------|---------------|---------|
| uni_router_taxonomy.json | attn_tensors [N,7] | MAG node list | — | attn_tensors [N,7] + compartment mapping |
| uni_router_state.json | — | — | — | Domain intersection weights |
| gate_index.json | Yes | No | Optional | Yes |
| relation_graph.json | Yes | No | No | Yes |
| slot_definitions.json | Yes | No | No | Yes |
| SC/FC connectome matrices | — | Optional (mock if absent) | — | From connectome_mapping.json |
| CoNLL-U treebank | — | — | — | Morphological assertion (A_M) data |
| Domain constants | — | — | Optional | Yes (per-domain doubt/salience baselines) |

---

## 2. Key Architectural Diffs

### Diff A: Flat axes → Hierarchical L1/L2 gating

**Before (early prototypes):** 7 axes treated as equal channels. Every axis attended to every node.

**After (v003 + canonical):** L1 axes (WHAT, WHERE, WHEN) are unconditional. L2 axes (WHY, WHO, HOW, WHICH) are gated by L1 confidence via sigmoid. Doubt > 0.5 requires 2+ L1 axes grounded. Doubt > 0.8 blocks all L2.

**Code delta:** `sixw1h_router.py` — `_L2_NODE_DEPS` dict with `doubt` parameter in `route()`.

### Diff B: Single FFN → Compartment MoE

**Before (taxonomy_gpt):** Every layer has one FFN. No routing.

**After (canonical):** Every layer has N compartment FFNs, top-k routed by tag + connectome + trust. Load balancing via Mixtral-style auxiliary loss.

**Code delta:** `model/moe/router.py` (new), `model/moe/load_balancer.py` (new), `model/compartments/*.py` (adapt from brain_moe).

### Diff C: No memory → Episodic + Consolidation

**Before:** Either no memory (taxonomy_gpt) or simple vector store (brain_moe).

**After:** FAISS-based episodic store + prioritized replay buffer (REM/NREM) + teacher-student consolidation + VAE schema extraction.

**Code delta:** `memory/episodic_store.py`, `memory/replay_buffer.py`, `memory/consolidation.py` (all new).

### Diff D: No differential → Predictive Coding

**Before:** No surprise tracking.

**After:** PriorStore per compartment → SurpriseTracker (|current − prior|) → TrustUpdater (EMA, λ/α). Surprise triggers trust re-evaluation and gates L2 access.

**Code delta:** `differential/prior_store.py`, `differential/surprise.py`, `differential/trust_updater.py` (all new).

### Diff E: Taxonomy as learned → Taxonomy as frozen prior

**Before (brain_moe):** MAG node embeddings are `nn.Parameter` — learned during training.

**After (taxonomy_gpt + canonical):** `node_hvs` are loaded as `register_buffer` — frozen, never trained. The taxonomy is a hard prior injected as attention bias.

**Code delta:** `register_buffer("node_hvs", ...)` vs `nn.Parameter(...)`.

---

## 3. Adaptation Priority (What to Adapt First)

| Priority | Source Module | Target Module | Reason |
|----------|--------------|---------------|--------|
| **CRITICAL** | v003 `ryg_gate.py` | `src/magi/gating/ryg_gate.py` | Foundation for all gating — G/Y/R per-node state, G-lock propagation, PTSD tracking |
| **CRITICAL** | v003 `sixw1h_router.py` | `src/magi/gating/sixw1h_router.py` | L1/L2 dependency enforcement — the core architectural correction |
| **HIGH** | v003 `l1_l2_gating.py` | `src/magi/gating/l1_l2_gating.py` | Sigmoid gate formula + attribute grounding — implements the mathematical trust boundary |
| **HIGH** | v003 `gate_logic.py` | `src/magi/gating/gate_logic.py` | GateLogic + PTSDTracker — required for live confidence updates during training |
| **MEDIUM** | v003 `gated_cross_attn.py` | `src/magi/model/attention/taxonomy_cross_attention.py` | Already inlined in taxonomy_gpt variant — canonical version needs HF module integration |
| **MEDIUM** | v003 `schema_compiler.py` | `src/magi/config/schema_compiler.py` | Compiles uni_router_taxonomy.json → 7 build artifacts including compartment_index.json |
| **LOW** | src_001 `cognitive_signal_bus.py` | `src/magi/signal_bus/cognitive_signal_bus.py` | Already preserved as variant — canonical version integrates with HumGPTModel.forward() |
| **LOW** | v003 `coach_injector.py` | `src/magi/journal/coach_injector.py` | oral_verb_map injection — low priority until REPL is built |

---

## 4. What Each Variant Contributes to the Canonical Model

### taxonomy_gpt → hum_gpt
- ✅ SixW1HRouter with L1/L2 dependency gating
- ✅ RYGGate with per-node G/Y/R state + G-lock propagation
- ✅ AttributeGatedCrossAttention with 3-bias injection pattern
- ✅ Frozen taxonomy loading pattern (node_hvs, attn_tensors, gate_index, relation_graph, slot_definitions)
- ✅ Top-k candidate filtering with attribute matching
- ✅ TaxonomyGPTConfig → HumGPTConfig parameter mapping

### brain_moe → hum_gpt
- ✅ 8 compartment expert architectures (Brainstem, Occipital, Thalamus, Parietal, Temporal, Limbic, Frontal, Cerebellar)
- ✅ ConnectomeConfig with SC/FC matrices + learnable bias
- ✅ ComplexityLevel developmental gestation cycle
- ✅ DPMGatedOutput with D/P/M sampling
- ✅ MotorSignalBus compartment fusion
- ✅ ThalamicRelay priority gating
- ✅ CoachingSignal + PTGap dataclasses

### cognitive_bus → hum_gpt
- ✅ 8-state InferenceCycleState machine (IDLE → PERCEIVE → QUERY → CANDIDATE_GEN → GATE → SETTLE → EMIT → SELF_REFERENCE)
- ✅ EMA tracking for doubt/salience/conflict
- ✅ DomainConstants per taxonomy domain
- ✅ Fast balance loop (200 Hz) for vestibular/proprioceptive correction
- ✅ Developmental level unlocking
- ✅ EventLog for journal-free signal capture
