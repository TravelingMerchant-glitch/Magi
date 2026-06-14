# Train-TODO — Training Runs & Experiments

Training-specific task tracker. For code and implementation tasks, see `TODO.md`.
Each run records: config, data, steps, time, loss, checkpoint path, and notes.

**Designations:** `[local]` this machine (CPU, 4GB) | `[spare]` spare PC (Ryzen, 8GB) | `[cloud]` Colab T4 (16GB VRAM)

---

## Active Runs

| ID | Run | Tag | Status | Start | ETA | Checkpoint |
|----|-----|-----|--------|-------|-----|------------|
| R01 | V3 Base L0→L3 (tiny, QA data) | `[cloud]` | `ready` | — | ~10 min | Drive:/magi_checkpoints/ |

---

## Run Queue

### Stage 1: Base Models

| ID | Run | Config | Data | Steps | Tag | Est. Time | Depends On |
|----|-----|--------|------|-------|-----|-----------|------------|
| R01 | V3 Base L0→L3 word-level | tiny (9.9M) | QA 10K | 5,000 | `[cloud]` | 10 min | — |
| R02 | GPU throughput calibration | tiny/small/base | synthetic | 100 each | `[cloud]` | 5 min | R01 |
| R03 | V3 Base L0→L5 full curriculum | tiny (9.9M) | QA 10K | 7,000 | `[cloud]` | 15 min | R01 |
| R04 | BPE Base L0→L3 | small (50M) | TinyStories 50K | 10,000 | `[cloud]` | 1 hour | BPE migration |

### Stage 2: Conversational & Narrative

| ID | Run | Config | Data | Steps | Tag | Est. Time | Depends On |
|----|-----|--------|------|-------|-----|-----------|------------|
| R05 | TinyStories narrative | small (50M) | TinyStories 100K | 20,000 | `[cloud]` | 2 hours | R04 |
| R06 | DailyDialog multi-turn | small (50M) | DailyDialog + format | 15,000 | `[cloud]` | 1.5 hours | R04 |
| R07 | Narrative + QA mixed | small (50M) | TinyStories + QA 50K | 20,000 | `[cloud]` | 2 hours | R05 |
| R08 | Conversational ablation | small (50M) | TinyStories 50K | 10,000 | `[spare]` | overnight | R04 |

### Stage 3: CoT & Reasoning

| ID | Run | Config | Data | Steps | Tag | Est. Time | Depends On |
|----|-----|--------|------|-------|-----|-----------|------------|
| R09 | Think-trace CoT | small (50M) | batch_dict_traces 20K | 15,000 | `[cloud]` | 1.5 hours | R04 |
| R10 | CoT + QA reasoning | small (50M) | Think traces + CommonsenseQA | 25,000 | `[cloud]` | 2.5 hours | R09 |
| R11 | CoT vs no-CoT compare | small (50M) | CommonsenseQA (with/without) | 15,000 | `[cloud]` | 1.5 hours | R09 |

### Stage 4: Scaling & Benchmarks

| ID | Run | Config | Data | Steps | Tag | Est. Time | Depends On |
|----|-----|--------|------|-------|-----|-----------|------------|
| R12 | 150M base L0→L3 | base (150M) | QA + web 200K | 50,000 | `[cloud]` | 5 hours | R07 |
| R13 | 150M full curriculum | base (150M) | Staged L0→L5 500K | 100,000 | `[cloud+]` | 10+ hours | R12 |
| R14 | Compartment ablation study | small (50M) | TinyStories 50K | 10,000 × 6 | `[cloud]` | 6 hours | R05 |
| R15 | Dense baseline comparison | small (50M) | TinyStories 50K | 10,000 | `[cloud]` | 1 hour | R05 |
| R16 | Pythia-style scaling run | base (150M) | Mixed web 500M | 50,000 | `[cloud+]` | 8+ hours | R12 |

### Stage 5: Production & Deployment

| ID | Run | Config | Data | Steps | Tag | Est. Time | Depends On |
|----|-----|--------|------|-------|-----|-----------|------------|
| R17 | GGUF convert + quantize | small (50M) | — | — | `[local]` | 1 hour | R07 |
| R18 | 4-bit vs 8-bit vs fp16 benchmark | small (50M) | — | — | `[local]` | 1 hour | R17 |
| R19 | llama.cpp inference test | small (50M) | — | — | `[local]` | 30 min | R17 |
| R20 | HF Space deployment | small (50M) | — | — | `[local]` | 2 hours | R17 |

---

## 6W1H Training Goals & Milestones

### WHAT (Entity Grounding)
- [ ] B1: Entity recognition accuracy > 80% on 6W1H-tagged test set
- [ ] B2: Occipital compartment activation correlates with noun/PROPN tokens (r > 0.7)
- [ ] **Milestone:** Model correctly grounds 500+ distinct entities without confusion

### WHERE (Spatial Binding)
- [ ] B3: Parietal cross-attention to taxonomy nodes for location tokens
- [ ] B4: WHERE-tagged token routing accuracy > 70%
- [ ] **Milestone:** Model distinguishes "in London" vs "in Paris" with different internal representations

### WHEN (Temporal Sequence)
- [ ] B5: Temporal pattern retrieval accuracy (cosine similarity > 0.8 for known sequences)
- [ ] B6: WHEN-tagged tokens correctly route to TemporalExpert
- [ ] **Milestone:** Model predicts temporal order (before/after) on structured sequences

### WHY (Causal Reasoning)
- [ ] B7: Limbic compartment activates on causal connectives (because, therefore, thus)
- [ ] B8: CoT reasoning chain coherence score > 0.6 (human eval or automated metric)
- [ ] **Milestone:** Model generates "X because Y" chains where Y is a plausible cause of X

### WHO (Agent Attribution)
- [ ] B9: Agent identification accuracy > 80% in multi-agent stories
- [ ] B10: WHO-tagged tokens route to Occipital (person NER) + Parietal (spatial context)
- [ ] **Milestone:** In multi-turn conversation, model tracks who said what

### HOW (Procedural)
- [ ] B11: Frontal connectome attention distributes across active compartments
- [ ] B12: DPM output mode distribution shifts from Deterministic→Probabilistic on novel inputs
- [ ] **Milestone:** Model generates step-by-step procedures (e.g., "to make tea: first... then...")

### WHICH (Selection)
- [ ] B13: WHICH-tagged comparative tokens show distinct attention patterns
- [ ] B14: Model correctly selects among alternatives in multiple-choice QA
- [ ] **Milestone:** >50% accuracy on CommonsenseQA multiple choice (chance = 20%)

---

## Quick Wins for Tonight

- [ ] **R01** — Run full L0→L3 on GPU (~10 min) → first GPU-trained checkpoint
- [ ] **R02** — Calibrate throughput for tiny/small/base on T4
- [ ] **GGUF convert** — Convert R01 checkpoint, test with llama.cpp
- [ ] **Inference test** — Generate from R01, document gate/compartment state

---

## Data Roadmap

| Dataset | Records | Tokens (est.) | Primary Axes | Status |
|---------|---------|---------------|-------------|--------|
| ScienceQA | 12,726 | ~17.5M | WHAT, HOW, WHY | Tagged ✅ |
| CommonsenseQA | 9,741 | ~3.7M | WHY, WHICH, WHO | Tagged ✅ |
| MMLU | 14,327 | ~8.6M | WHAT, all | Tagged ✅ (5K subset) |
| World History QA | 376 | ~0.3M | WHEN, WHERE | Tagged ✅ |
| Psychology QA | 9,846 | ~5.1M | WHY | Tagged ✅ |
| **TinyStories** | 3M+ | ~500M | WHAT, HOW, narrative | Need to download + tag |
| **DailyDialog** | 13,118 | ~2M | WHY, HOW, multi-turn | Need to download + tag |
| **OpenWebText** | 8M+ | ~8B | All axes | For scaling stage |
