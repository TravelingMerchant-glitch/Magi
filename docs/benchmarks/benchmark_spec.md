# Benchmark Specification — MAGI Variant & 6W1H Testing

Defines testable benchmarks for each preserved variant and for 6W1H-specific architectural claims.
Each benchmark includes: what is measured, how to measure it, pass criteria, and the relevant variant.

---

## 1. Common Benchmarks (All Variants)

### B1: Import Integrity

| Field | Value |
|-------|-------|
| **Measure** | All variant modules import without errors in their target environment |
| **Method** | `python -c "from magi.variants import get_variant; get_variant('{name}')"` |
| **Variants** | taxonomy_gpt, brain_moe, cognitive_bus |
| **Pass** | Clean import, no ImportError, no missing dependency crash |
| **Fail** | Any import error for required dependencies |

### B2: Forward Pass Shape Contract

| Field | Value |
|-------|-------|
| **Measure** | Forward pass produces expected tensor shapes |
| **Method** | Feed fixed-shape input → verify output dict keys and tensor dimensions |
| **Variants** | taxonomy_gpt (B=2, T=16, V=2048 → logits [2,16,2048]), brain_moe (B=2, T=16, V=50000 → logits [2,50000]) |
| **Pass** | All output tensors match expected shapes |
| **Fail** | Shape mismatch or missing keys |

### B3: Deterministic Seed Reproducibility

| Field | Value |
|-------|-------|
| **Measure** | Same seed, same input → same output (within float tolerance) |
| **Method** | `torch.manual_seed(42)` → forward → compare logits with second seeded run |
| **Variants** | taxonomy_gpt, brain_moe |
| **Pass** | `torch.allclose(logits_1, logits_2, atol=1e-5)` |
| **Fail** | Divergent outputs |

### B4: Save/Load Round-Trip (HF Compat)

| Field | Value |
|-------|-------|
| **Measure** | Model survives `save_pretrained` → `from_pretrained` with identical weights |
| **Method** | Save → load → compare state_dict keys and parameter equality |
| **Variants** | hum_gpt (canonical), taxonomy_gpt (manual state_dict) |
| **Pass** | All parameter tensors equal after round-trip |
| **Fail** | Missing or divergent parameters |

---

## 2. 6W1H-Specific Benchmarks

### B5: L1/L2 Dependency Enforcement

| Field | Value |
|-------|-------|
| **Measure** | L2 nodes (WHY, WHO, HOW, WHICH) are excluded from candidates when their L1 prerequisites are not grounded |
| **Method** | Set `l1_grounded = {0}` (WHAT only) → verify L2 nodes with dominant axes 3-6 are masked in cand_mask |
| **Variant** | taxonomy_gpt |
| **6W1H doc ref** | `6w1h_trust_engine.md` — L1/L2 dependency hierarchy |
| **Pass** | `cand_mask[l2_nodes].sum() == 0` when L1 deps unmet |
| **Fail** | L2 nodes appearing in candidate set without L1 grounding |

### B6: Doubt Escalation Thresholds

| Field | Value |
|-------|-------|
| **Measure** | Doubt > 0.5 requires 2+ L1 grounded; doubt > 0.8 blocks all L2 |
| **Method** | Route with `doubt=0.0` → verify L2 open → route with `doubt=0.6` → verify L2 requires 2 L1 → route with `doubt=0.9` → verify all L2 blocked |
| **Variant** | taxonomy_gpt (SixW1HRouter) |
| **6W1H doc ref** | `6w1h_trust_engine.md` — Doubt escalation |
| **Pass** | Progressive L2 blocking matches doubt thresholds |
| **Fail** | L2 nodes open despite high doubt |

### B7: G/Y/R Gate Color Transitions

| Field | Value |
|-------|-------|
| **Measure** | Nodes transition GREEN ↔ YELLOW ↔ RED per the weight accumulation formula |
| **Method** | Initialize node at YELLOW → feed confidence=0.8 → verify GREEN → feed ptsd=0.6 → verify RED |
| **Variant** | taxonomy_gpt (RYGGate) |
| **6W1H doc ref** | `6w1h_trust_engine.md` — Weight accumulation formula W_a(t+1) = λ·W_a(t) + α·(F_score × I_score) |
| **Pass** | Correct color transitions for all test paths |
| **Fail** | Stuck color or incorrect transition |

### B8: G-Lock Propagation

| Field | Value |
|-------|-------|
| **Measure** | G-locked node boosts confidence of its contributes_to targets |
| **Method** | Lock node A (GREEN) → verify node B (A's contributes_to target) gets confidence bump |
| **Variant** | taxonomy_gpt (RYGGate.propagate_g_lock) |
| **6W1H doc ref** | `variant_assessment.md` — Contributes_to graph biasing |
| **Pass** | Target node confidence increases after G-lock propagation |
| **Fail** | No propagation effect |

### B9: Attribute-Gated Candidate Filtering

| Field | Value |
|-------|-------|
| **Measure** | Only nodes with matching attribute_potentials are included in cross-attention |
| **Method** | Set `query_attr_keys = {"physics.classical_mechanics"}` → verify only nodes with that attribute potential are in candidates |
| **Variant** | taxonomy_gpt |
| **6W1H doc ref** | `repo_synthesis.md` — Attribute-gated sparse cross-attention |
| **Pass** | `attr_mask` correctly filters to matching attribute nodes |
| **Fail** | Non-matching nodes in candidate set |

### B10: 6W1H → Transformer Mapping Correctness

| Field | Value |
|-------|-------|
| **Measure** | What/Who tokens → Q projection influence, Where/Which → K, When/Why → V, How → attention/output |
| **Method** | Ablation: zero out Q-proj → verify What/Who tokens lose influence. Zero K-proj → verify Where/Which tokens lose influence |
| **Variant** | hum_gpt (canonical, with interrogative tokenizer) |
| **6W1H doc ref** | `6w1hDocuments/6w1h Transformers.txt` — JSON schema mapping |
| **Pass** | Measurable per-axis influence drop on targeted ablation |
| **Fail** | No axis-specific degradation pattern |

---

## 3. Compartment-Specific Benchmarks

### B11: Compartment Curriculum Unlocking

| Field | Value |
|-------|-------|
| **Measure** | Compartments unlock at correct developmental levels |
| **Method** | Start L0 → verify only Brainstem+Occipital+Thalamus active → advance to L1 → verify Parietal unlocks → L2 → Temporal+Limbic → L3 → Cerebellum |
| **Variant** | brain_moe |
| **6W1H doc ref** | `curriculum.md` — L0-L5 developmental staging |
| **Pass** | Correct compartment set at each level |
| **Fail** | Wrong or missing compartments at a level |

### B12: Connectome Gating

| Field | Value |
|-------|-------|
| **Measure** | FrontalRouter only attends to compartments with SC connectivity > 0.2 |
| **Method** | Set SC[i,j]=0.1 → verify compartment j is masked for query i |
| **Variant** | brain_moe |
| **6W1H doc ref** | `blueprint.md` — FrontalRouter connectome gating |
| **Pass** | Low-connectivity compartments excluded from attention |
| **Fail** | Masked compartments still receiving attention weight |

### B13: Thalamic Priority Computation

| Field | Value |
|-------|-------|
| **Measure** | ThalamicRelay assigns higher priority to compartments with stronger activations |
| **Method** | Boost one compartment's output 10x → verify its priority weight increases vs baseline |
| **Variant** | brain_moe, cognitive_bus |
| **Pass** | Priority weight monotonic with activation strength |
| **Fail** | No correlation between activation and priority |

---

## 4. 40 Hz Cycle Benchmarks

### B14: State Transition Sequence

| Field | Value |
|-------|-------|
| **Measure** | tick() follows correct state sequence: IDLE→PERCEIVE→QUERY→CANDIDATE_GEN→GATE→SETTLE→EMIT→SELF_REFERENCE→IDLE |
| **Method** | Run one tick → verify state_sequence in output matches expected order |
| **Variant** | cognitive_bus |
| **6W1H doc ref** | `cognitive_signal_bus.md` — 8-state cycle |
| **Pass** | Exact state sequence |
| **Fail** | Missing or reordered states |

### B15: EMA Convergence

| Field | Value |
|-------|-------|
| **Measure** | Doubt/salience/conflict EMA tracks converge to stable values under constant input |
| **Method** | Run 100 ticks with constant token_confidence=0.8 → verify doubt converges (std of last 20 ticks < 0.01) |
| **Variant** | cognitive_bus |
| **6W1H doc ref** | `cognitive_signal_bus.md` — EMA signal tracking |
| **Pass** | EMA convergence within 100 steps |
| **Fail** | Oscillation or non-convergence |

### B16: Settle Loop Behavior

| Field | Value |
|-------|-------|
| **Measure** | When conflict > 0.5, SETTLE state re-loops until conflict decays below threshold (max 5 retries) |
| **Method** | Inject high-conflict state → verify settle_ticks > 0 and final conflict reduced |
| **Variant** | cognitive_bus |
| **6W1H doc ref** | `cognitive_signal_bus.md` — Settle state loop |
| **Pass** | Conflict decays and settle_ticks ≤ 5 |
| **Fail** | Infinite settle or no conflict reduction |

---

## 5. Taxonomy Mapping Benchmarks

### B17: Taxonomy Node → Compartment Assignment

| Field | Value |
|-------|-------|
| **Measure** | Every taxonomy node maps to exactly one brain_compartment |
| **Method** | Load uni_router_taxonomy.json → verify all nodes have non-empty brain_compartment field |
| **Pass** | 100% node coverage with valid compartment assignment |
| **Fail** | Missing or invalid assignments |

### B18: Attribute Potential Grounding

| Field | Value |
|-------|-------|
| **Measure** | Node attribute_potentials are grounded in physical/anatomical constants |
| **Method** | Sample 20 nodes → verify attribute_potential values are within plausible ranges for their domains |
| **Pass** | All sampled values in range |
| **Fail** | Out-of-range or unphysical values |

### B19: uni_router_state Weight Validation

| Field | Value |
|-------|-------|
| **Measure** | Domain intersection weights in uni_router_state.json are valid probabilities [0,1] |
| **Method** | Parse all weight fields → assert 0 ≤ w ≤ 1 |
| **Pass** | All weights in [0,1] |
| **Fail** | Out-of-range weights |

---

## 6. Dataset Mapping Benchmarks (6W1H Citations)

### B20: 6W1H → NLP Dataset Coverage

| Field | Value |
|-------|-------|
| **Measure** | Each 6W1H axis has at least one mapped standard NLP dataset |
| **Method** | Verify dataset coverage per the citation mapping: TREC→What/Which, CoNLL→Who/Where/When, PropBank→Why/How |
| **6W1H doc ref** | `6w1hDocuments/6w1h Citations.txt` — Dataset mapping table |
| **Pass** | All 7 axes covered by at least one dataset |
| **Fail** | Uncovered axis |

### B21: CoNLL-U POS → Morphological Assertion

| Field | Value |
|-------|-------|
| **Measure** | CoNLL-U reader correctly extracts word→UPOS and word→morphological features for trust engine A_M assertion |
| **Method** | Load en_ewt-ud-train.conllu → verify word_upos["running"] contains "VERB", word_morph["running"] contains Tense=Pres\|VerbForm=Ger |
| **Variant** | conllu_reader (from v003) |
| **Pass** | Correct POS and morphological feature extraction |
| **Fail** | Missing or incorrect features |

---

## Running Benchmarks

```bash
# Common benchmarks
python -m pytest tests/test_benchmarks.py -k "B1 or B2 or B3 or B4"

# 6W1H-specific
python -m pytest tests/test_benchmarks.py -k "B5 or B6 or B7 or B8 or B9 or B10"

# Compartment-specific
python -m pytest tests/test_benchmarks.py -k "B11 or B12 or B13"

# Signal bus
python -m pytest tests/test_benchmarks.py -k "B14 or B15 or B16"

# Taxonomy
python -m pytest tests/test_benchmarks.py -k "B17 or B18 or B19"

# Datasets
python -m pytest tests/test_benchmarks.py -k "B20 or B21"
```
