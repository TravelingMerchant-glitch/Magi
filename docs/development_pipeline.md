# Development Pipeline — Phases, Benchmarks & Milestones

The end-to-end development pipeline for MAGI: from current state through first trained model
to optimization targets. Each milestone maps to a phase, a benchmark set, and a verification gate.

---

## Pipeline Overview

```
P0 ──► P0.5 ──► P1 ──► P2 ──► P3 ──► P4 ──► P5 ──► PU ──► PO
DONE    DONE    DONE   DONE   DONE   DONE   ACTIVE  PLANNED PLANNED
                                            [Train]  [UI]   [Optimize]
V0 ✅ (28/28)  V1 ✅ (331 tok/s, loss ↓)
```

**Parallel tracks:**
- `PX` (formalize claims) runs alongside P1-P5
- `PS` (script extraction) runs alongside P2-P5
- `PU` (UI/UX) starts at P5, continues through PO

---

## Phase Gates & Verification

### P0: Foundation ✅
| Gate | Criteria | Status |
|------|----------|--------|
| G0.1 | Package imports cleanly (`import magi`) | ✅ |
| G0.2 | Config serialization round-trip | ✅ |
| G0.3 | All 3 variants importable via registry | ✅ |
| G0.4 | HF model skeleton forward pass runs | ✅ |
| G0.5 | 15+ spec docs indexed and routed | ✅ |

### P0.5: Packaging & Docs Infra (CURRENT)
| Gate | Criteria | Status |
|------|----------|--------|
| G0.5.1 | Editable install working | ✅ |
| G0.5.2 | Taxonomy data copied to data/taxonomy/ | ✅ |
| G0.5.3 | Module legend published | ✅ (today) |
| G0.5.4 | Development pipeline documented | ✅ (today) |
| G0.5.5 | Resource map published | Pending |
| G0.5.6 | MoE compatibility analysis | Pending |
| G0.5.7 | All remaining module stubs created | Pending |

### P1: Gating Infrastructure (NEXT)
| Gate | Criteria | Benchmark Ref |
|------|----------|--------------|
| G1.1 | RYGGate ported from v003, gate transitions verified | B7: G/Y/R Gate Color Transitions |
| G1.2 | SixW1HRouter L1/L2 dependency enforcement verified | B5: L1/L2 Dependency Enforcement |
| G1.3 | Doubt escalation thresholds verified | B6: Doubt Escalation Thresholds |
| G1.4 | G-lock propagation verified | B8: G-Lock Propagation |
| G1.5 | Attribute-gated candidate filtering verified | B9: Attribute-Gated Candidate Filtering |
| G1.6 | All gating unit tests pass | — |

### P2: Signal Bus & Journal
| Gate | Criteria | Benchmark Ref |
|------|----------|--------------|
| G2.1 | 8-state cycle sequence correct | B14: State Transition Sequence |
| G2.2 | EMA convergence within 100 steps | B15: EMA Convergence |
| G2.3 | Settle loop max 5 retries | B16: Settle Loop Behavior |
| G2.4 | JournalCapture writes valid JSONL | — |
| G2.5 | CoachInjector maps oral_verb_map correctly | — |

### P3: MoE Core & HF Compatibility
| Gate | Criteria | Benchmark Ref |
|------|----------|--------------|
| G3.1 | All 8 compartments instantiate and forward | B2: Forward Pass Shape Contract |
| G3.2 | Compartment curriculum unlocking correct | B11: Compartment Curriculum Unlocking |
| G3.3 | Connectome gating excludes low-SC compartments | B12: Connectome Gating |
| G3.4 | Thalamic priority monotonic with activation | B13: Thalamic Priority Computation |
| G3.5 | 6W1H→Transformer mapping correct under ablation | B10: 6W1H → Transformer Mapping |
| G3.6 | HF save/load round-trip | B4: Save/Load Round-Trip |
| G3.7 | Deterministic seed reproducibility | B3: Deterministic Seed Reproducibility |

### P4: Memory & Consolidation
| Gate | Criteria | Benchmark Ref |
|------|----------|--------------|
| G4.1 | EpisodicStore capacity/FIFO correct | — |
| G4.2 | ReplayBuffer REM/NREM sampling correct | — |
| G4.3 | Consolidation loss decreases over replay steps | — |
| G4.4 | Sleep/wake cycle scheduling correct | — |

### P5: Training & Integration
| Gate | Criteria | Benchmark Ref |
|------|----------|--------------|
| G5.1 | CurriculumDataset level-aware filtering | — |
| G5.2 | CurriculumTrainer advances through L0→L3 minimum | — |
| G5.3 | Live compaction prunes without loss spike | — |
| G5.4 | REPL interface: `:think`, `:gap`, `:trail`, `:session` commands | — |
| G5.5 | End-to-end: tokenize→forward→replay→advance | — |
| G5.6 | GGUF conversion: model → GGUF format (via training/utils/gguf/ pipeline) | — |
| G5.7 | GGUF training: train directly in GGUF format for further speedup | — |

### PU: UI/UX — CLI + REPL
| Gate | Criteria |
|------|----------|
| GU.1 | CLI: `magi-train --config tiny --data path` runs |
| GU.2 | REPL: `:level`, `:gate`, `:coach`, `:trail` commands |
| GU.3 | Activation trail visible per token (WHAT→WHERE→WHEN→WHY→HOW) |
| GU.4 | Session persistence and resumption |

### PO: Optimization Goals
| Gate | Criteria | Target |
|------|----------|--------|
| GO.1 | Perplexity (WikiText) below 50 | 6.76M params, 1.3M tokens, ~1.1h CPU |
| GO.2 | BLiMP grammatical knowledge above 75% | With 6W1H axis tags as syntactic prior |
| GO.3 | ARC-Easy above random+2σ (>35%) | L0-L1 curriculum levels |
| GO.4 | HellaSwag above 30% (llm.c GPT-2 124M: 29.9%) | Comparable to 124M model at 18× fewer params |
| GO.5 | Gate violation rate < 1% | L1→L2 structural enforcement |
| GO.6 | Activation trail completeness > 95% | Per-token 6W1H attribution |
| GO.7 | GGUF model runs on edge device (< 500MB) | Via training/utils/gguf/ conversion pipeline |
| GO.4 | L1→L2 dependency enforcement rate 100% | B5 |
| GO.5 | G/Y/R gate transition correctness 100% | B7 |
| GO.6 | EMA convergence within 50 steps | B15 |
| GO.7 | Full 21-benchmark suite pass (all gates) | B1-B21 |

---

## Milestone Map

```
v0.1.0 ──── P0 complete (Foundation)
   │
v0.2.0 ──── P0.5 + P1 complete (Packaging + Gating)
   │
v0.3.0 ──── P2 + P3 complete (Signal Bus + MoE Core)
   │
v0.4.0 ──── P4 complete (Memory & Consolidation)
   │
v0.5.0 ──── P5 complete (Training & Integration)
   │
v0.6.0 ──── PU complete (UI/UX — CLI + REPL)
   │
v1.0.0 ──── PO gates G1-G7 passed (Optimization targets met)
```

---

## Dataset Progression (per 6W1H Citations mapping)

| Level | Dataset | 6W1H Axes | Token Budget | Model Scale |
|-------|---------|-----------|-------------|-------------|
| L0 | WikiText-2 | WHAT (identity) | ~2M tokens | Tiny (~18M) |
| L1 | TREC | WHAT, WHICH | ~5K questions | Tiny |
| L2 | CoNLL-2003 | WHO, WHERE, WHEN | ~300K tokens | Small (~50M) |
| L3 | PropBank | WHY, HOW | ~1M tokens | Small |
| L4 | SQuAD | All 7 axes | ~100K QA pairs | Base (~150M) |
| L5 | Multi-task (OLMES subset) | All 7 axes | ~10M tokens | Base |

**Data volume guidance** (Chinchilla-optimal ~20 tokens/param, over-train at 2-10x):
- Tiny (18M): 360M–1.8B tokens
- Small (50M): 1B–5B tokens
- Base (150M): 3B–15B tokens

---

## Optimization Forecast

Targets for `PO` phase — measured against benchmark suite B1-B21:

| Metric | Baseline (random) | v0.5 Target | v1.0 Target | Human/SoTA |
|--------|-------------------|-------------|-------------|------------|
| WikiText PPL | — | < 50 | < 30 | ~20 (GPT-2 small) |
| BLiMP | 50% | > 75% | > 85% | ~89% |
| ARC-Easy | 25% | > 40% | > 60% | ~92% (Pythia 410M) |
| HellaSwag | 25% | > 30% | > 45% | ~85% |
| PIQA | 50% | > 55% | > 65% | ~80% |
| Gate correctness | — | 100% | 100% | N/A (proprietary) |
| L1→L2 enforcement | — | 100% | 100% | N/A (proprietary) |
| EMA convergence | — | < 100 steps | < 50 steps | N/A |
| Compaction safety | — | 0 rollbacks | 0 rollbacks | N/A |
