# Runtime→Training Live Learning Loop

**Date:** 2026-06-15
**Provisions reviewed:** `runtime_to_training.py`, `xp_calculator.py`, `batch_dict_traces.py`, `staging/import/raw/datasets/`
**Connects to:** forekit framework, motor_bus, compaction, curriculum advancement

---

## 1. What This Is

The MAGI architecture describes a closed-loop learning system where:
1. The model runs inference (generates tokens, gates evaluate, compartments activate)
2. The environment provides coaching (R/Y/G gates, oral_verb_map, PTSD tracking)
3. The result feeds back into training (runtime logs → training data)

The provisions found in `training/utils/` implement parts of this loop already:
- `runtime_to_training.py` — converts runtime tool call logs → training data
- `xp_calculator.py` — XP/grade system for curriculum advancement
- `batch_dict_traces.py` — L1+L2 axis extraction from dictionary data → 6W1H traces

This spec defines how these integrate into the canonical MAGI model.

---

## 2. The Loop

```
┌──────────────────────────────────────────────────────────────┐
│                     RUNTIME (Inference)                       │
│                                                               │
│  Input → Tokenizer(axis tags) → Model(gated forward) → Output │
│                                      │                        │
│                                      ▼                        │
│                              Gate evaluation (R/Y/G)          │
│                              Compartment routing              │
│                              Coach injection                 │
│                                      │                        │
│                                      ▼                        │
│                              Runtime log (tool calls,         │
│                              gate snapshots, coach blocks)    │
└──────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                     COMPACTION (Alignment)                    │
│                                                               │
│  runtime_to_training.py: runtime logs → training pairs        │
│  xp_calculator.py: compute XP from gate improvements          │
│  SessionPromoter: G-gated patterns → permanent aliases        │
│                                                               │
│  Decision: advance curriculum level?                          │
│           compact weights?                                    │
│           promote session knowledge?                          │
└──────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────┐
│                     TRAINING (Learning)                       │
│                                                               │
│  Training pairs from compaction phase                         │
│  + dataset pipeline (batch_dict_traces, sixw1h_dataset_gen)  │
│  + curriculum staging (per-level data)                        │
│                                                               │
│  → Fine-tune model                                            │
│  → Update trust weights                                       │
│  → Consolidate patterns                                       │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. Component Mapping

### 3.1 runtime_to_training.py → MotorBus Feedback

The `RuntimeToTrainingConverter` reads tool call logs and converts to training format.
In MAGI terms: this is the **motor_bus output feeding back into training**.

Current implementation: file-based (reads JSONL logs, writes training data).
Canonical integration:
- `CognitiveSignalBus` emits `BusEvent` during inference
- `JournalCapture` writes events
- `RuntimeToTrainingConverter` reads journal → generates training pairs
- Training pairs feed into `CurriculumTrainer`

### 3.2 xp_calculator.py → Curriculum Advancement

The `XPCalculator` tracks stat improvements and awards XP with class multipliers.
In MAGI terms: this is the **curriculum advancement metric**.

Current XP sources: skill learned, evaluation passed, grade improvement, stat milestone.
Canonical mapping:
- "skill learned" → new compartment unlocked at curriculum level
- "evaluation passed" → benchmark score above threshold
- "grade improvement" → gate color Y→G transition rate
- "stat milestone" → trust weight crossing green_threshold

### 3.3 batch_dict_traces.py → 6W1H Dataset Generation

Processes dictionary definitions through L1 resolver + L2 associator to extract
per-word axis vectors from real taxonomy node routing. Outputs:
```
{word, axis_vector: [WHAT_score, WHERE_score, WHEN_score, WHY_score, WHO_score, HOW_score, WHICH_score],
 assocs: [related_nodes], nodes: [matched_node_ids]}
```

This is **6W1H-pretagged data from dictionary definitions** — each word gets a 7-dim
axis vector grounded in the actual taxonomy. This is a higher-quality version of our
rule-based spaCy tokenizer — it uses the real taxonomy routing instead of POS heuristics.

---

## 4. Available Datasets (staging/import/raw/datasets/)

| Dataset | Size | 6W1H Relevance |
|---------|------|----------------|
| commonsense_qa | 3.7M total | WHY/HOW reasoning (causal + procedural questions) |
| scienceqa | 17.5M | WHAT/WHY (entity + causal, grade-school science) |
| mmlu | 8.5M total | All 7 axes (57 subjects, multi-task knowledge) |
| psychology | 5.1M | WHY (causal attribution, motivation) |
| pubmedqa | 2.2M | WHAT/WHY/HOW (biomedical entity + causal + procedural) |
| strix_philosophy | 61.4M | WHY/HOW (deep causal/procedural reasoning) |
| world_history | 307K | WHEN/WHERE (temporal + spatial) |
| medmcqa | 4.6M | WHAT (entity, medical knowledge) |

**Total available: ~103M tokens of QA data across all 6W1H axes.**

---

## 5. Integration Plan

### Phase 5a: Live Loop Prototype
1. Load one of the smaller QA datasets (commonsense_qa or world_history)
2. Tag with InterrogativeTokenizer (spaCy POS/NER → axis tags)
3. Run through batch_dict_traces for taxonomy-grounded axis vectors
4. Feed into model with gate tracking
5. Convert gate snapshots + coach blocks → training pairs via runtime_to_training pattern
6. Fine-tune model on the generated pairs

### Phase 5b: XP-Driven Curriculum
1. Track gate transition rates (Y→G) per axis
2. Compute "XP" as: GREEN_token_count × axis_multiplier × compartment_weight
3. When XP crosses threshold for current level, advance curriculum
4. Log XP trajectory for benchmark comparison

### Phase 5c: Compaction Alignment
1. After each curriculum level, run LiveCompactor
2. Prune low-importance weights (compartments that learned less at this level)
3. Reallocate capacity to high-importance pathways
4. This is the "compaction as learning alignment" — the model's architecture
   literally reshapes to match what it learned

---

## 6. Timeline (Revised with Provisions)

| Phase | Data | Time (CPU) | Uses |
|-------|------|-----------|------|
| V1 | 100 random tokens | ~1 min | Loss check |
| V2 | 500 dict traces (batch_dict_traces output) | ~5 min | Gate trajectory with real taxonomy vectors |
| V3-L0 | 12K tokens (world_history_qa, WHAT-filtered) | ~3 min | First level baseline |
| V3-L1 | 150K tokens (commonsense_qa, WHERE/WHICH subset) | ~45 min | Spatial level |
| V3-L2 | 300K tokens (scienceqa, WHEN temporal subset) | ~1.5 hr | Episodic level |
| V4-L3 | Runtime→Training loop: 100 tool calls → training pairs → fine-tune | ~30 min | Live learning proof-of-concept |
| V4-L4 | XP-driven advancement: track gate trajectory, auto-advance curriculum | ~1 hr | Automated curriculum |

Total to first publishable result (V3-L0 through V3-L2): **~2.5 hours CPU.**
