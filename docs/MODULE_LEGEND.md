# Module Legend — Namespace Keys, Phase Groups, Task Types

Standardized keys used across TODO.md, PROJECT.md, PLAN.md, and proglog.md.
Every module, phase, and task type has a canonical short code.

---

## 1. Subpackage Namespace Map

```
magi.                          # Root package
├── config/                    # [CFG] Configuration & paths
│   ├── __init__               # Canonical path resolution (CONFIG_DIR, DATA_DIR, etc.)
│   ├── configuration          # HumGPTConfig (HF PretrainedConfig)
│   ├── compartment_spec       # CompartmentSpec dataclass
│   ├── curriculum_config      # CurriculumConfig with level unlocks
│   ├── differential_config    # DifferentialConfig (prior/surprise)
│   ├── replay_config          # ReplayConfig (REM/NREM)
│   └── regex/                 # 19 JSON taxonomy classifier files (legacy)
│
├── types                      # [TYP] Shared enums & dataclasses
│
├── variants/                  # [VAR] Preserved standalone variants
│   ├── _registry              # VARIANT_REGISTRY + get_variant()
│   ├── taxonomy_gpt           # Dense taxonomy-gated (~18M)
│   ├── brain_moe              # 8-compartment MoE (~25M)
│   └── cognitive_bus          # 40 Hz orchestrator (no-ML)
│
├── model/                     # [MOD] Model architecture (HF-compatible)
│   ├── modeling_hum_gpt       # HumGPTModel + HumGPTForCausalLM
│   ├── compartments/          # 8 brain experts + MotorBus
│   │   ├── base               # BaseCompartment (abstract)
│   │   ├── brainstem          # Autonomic regulation, positional encoding
│   │   ├── occipital          # Token embedding (WHAT→Q)
│   │   ├── thalamus           # Priority gating, doubt computation
│   │   ├── parietal           # Taxonomy cross-attention (WHERE→K)
│   │   ├── temporal           # Pattern store/retrieve (WHEN→V)
│   │   ├── limbic             # Emotional modulation (WHY)
│   │   ├── frontal            # Connectome-gated routing (HOW:plan)
│   │   ├── cerebellar         # Refinement/smoothing (HOW:refine)
│   │   └── motor              # Compartment fusion (HOW:execute)
│   ├── moe/                   # Mixture of Experts routing
│   │   ├── router             # 3-level: tag→connectome→trust
│   │   ├── load_balancer      # Mixtral aux loss formula
│   │   └── expert_registry    # Curriculum-gated expert activation
│   ├── attention/             # Attention variants
│   │   ├── interrogative      # 6W1H-decomposed Q/K/V
│   │   ├── connectome         # Cross-compartment attention
│   │   └── taxonomy_cross     # Frozen taxonomy bias injection
│   └── output/                # Output heads
│       ├── dpm_head           # D/P/M-gated output projection
│       └── sampling           # DPM sampling strategies
│
├── gating/                    # [GAT] Trust gating infrastructure
│   ├── ryg_gate               # R/Y/G state machine, G-lock propagation
│   ├── sixw1h_router          # L1/L2 dependency enforcement
│   ├── l1_l2_gating           # Sigmoid gate formula, attribute grounding
│   ├── gate_logic             # GateLogic, PTSDTracker
│   └── gated_cross_attn       # AttributeGatedCrossAttention
│
├── signal_bus/                # [SIG] 40 Hz cognitive signal bus (Phase 2)
│   ├── cycle_state            # 8-state InferenceCycleState
│   ├── cognitive_signal_bus   # EMA tracking, ring buffer, 10 signal types
│   ├── coaching               # CoachInjector, 9-state oral_verb_map
│   ├── journal_capture        # JournalCapture, session isolation, JSONL
│   └── session_promoter       # G-gated promotion, backprop_uuid
│
├── memory/                    # [MEM] Episodic memory & consolidation
│   ├── episodic_store         # FAISS-based pattern store
│   ├── replay_buffer          # REM/NREM prioritized replay
│   ├── consolidation          # Teacher-student replay training
│   ├── schema_extractor       # VAE-based schema extraction
│   └── sleep_scheduler        # Wake/sleep/compact cycle
│
├── differential/              # [DIF] Predictive coding
│   ├── prior_store            # Belief state buffer per compartment
│   ├── surprise               # SurpriseTracker (|current−prior|)
│   └── trust_updater          # EMA trust update per compartment
│
├── curriculum/                # [CUR] Developmental staging
│   ├── interrogative_stack    # 6W1H progression tracker
│   ├── controller             # Level gating, metric checks
│   ├── metrics                # AdvancementMetrics
│   └── critical_period        # Freeze/thaw plasticity windows
│
├── trust/                     # [TRU] Trust-gated axiomatic engine
│   ├── assertions             # AssertionResult + TrustSignature
│   └── engine                 # TrustGatedAxiomaticEngine
│
├── engine/                    # [ENG] Deterministic state engine
│   └── state_engine           # X→Y→Z→§→X' recursive cycle
│
├── tokenization/              # [TOK] Interrogative tokenizer
│   ├── interrogative_tokenizer # HF wrapper with WH-tagging
│   ├── wh_lexicon             # WH_LEXICON, WH_PATTERNS
│   ├── tag_vocab              # TAG_VOCAB, TAG_TO_COMPARTMENT
│   └── data_collator          # InterrogativeDataCollator
│
├── training/                  # [TRN] Training utilities (20+ pre-existing files)
│   ├── utils/sixw1h_dataset_gen  # 6W1H training pairs from taxonomy DAG
│   ├── utils/gguf/training_engine # CPU/GPU training with Unsloth fallback
│   ├── utils/gguf/train_with_unsloth  # LoRA fine-tuning
│   ├── utils/gguf/            # Full GGUF pipeline (7 files)
│   ├── utils/gap_analyzer     # Comprehensive gap analysis (66KB)
│   └── utils/visual/          # Brain viz, entity necromancer
│
├── scripts/                   # [SCR] CLI entry points
│   ├── train_with_curriculum  # Full curriculum training loop
│   ├── eval_interrogative     # Per-axis evaluation
│   ├── replay_demo            # Standalone replay visualization
│   ├── interrogative_loop     # Tiny prototype (synthetic cycle)
│   └── train_hum_gpt          # Standard (non-curriculum) training
│
└── utils/                     # [UTL] Utility modules
    ├── ema_tracker            # EMA tracking for signals
    ├── circadian              # Circadian phase modulation
    └── checkpointing          # Save/resume with curriculum state
```

---

## 2. Phase Code Legend

Used in TODO.md, PROJECT.md, PLAN.md headers:

| Code | Phase | Status | Description |
|------|-------|--------|-------------|
| `P0` | Phase 0 — Foundation | **DONE** | README, docs/index, paths, types, variants, HF skeleton |
| `P0.5` | Phase 0.5 — Packaging & Docs Infra | **ACTIVE** | venv, MoE analysis, forekit, benchmarks, gap analysis |
| `P1` | Phase 1 — Gating Infrastructure | NEXT | Adapt v003 gating modules → magi.gating |
| `P2` | Phase 2 — Signal Bus & Journal | PLANNED | omega_signal_bus, coach_injector, journal_capture |
| `P3` | Phase 3 — MoE Core & HF Compat | PLANNED | 8 compartments, 3-level router, taxonomy cross-attn |
| `P4` | Phase 4 — Memory & Consolidation | PLANNED | EpisodicStore, ReplayBuffer, sleep/wake cycle |
| `P5` | Phase 5 — Training & Integration | PLANNED | CurriculumTrainer, compaction, REPL, notebooks |
| `PX` | Phase X — Formalize Missing Claims | PLANNED | 10 unformalized architectural claims |
| `PS` | Phase S — Script Extraction | PLANNED | 5 scripts: 1 extracted, 4 stubs |
| `PU` | Phase U — UI/UX (CLI + REPL) | PLANNED | Front-facing UX design, CLI, REPL interface |
| `PO` | Phase O — Optimization Goals | PLANNED | Benchmarks, milestones, scaling targets |

---

## 3. Task Type Legend

Used when tagging tasks across documents:

| Tag | Meaning | Example |
|-----|---------|---------|
| `[SPEC]` | Specification/documentation writing | "Write ADR for MoE routing decision" |
| `[CODE]` | Implementation (new code) | "Implement OccipitalExpert" |
| `[ADAPT]` | Adaptation from legacy/v003 | "Adapt ryg_gate.py → magi.gating" |
| `[TEST]` | Test writing | "Unit tests for gate transitions" |
| `[INFRA]` | Infrastructure/setup | "Configure poetry venv" |
| `[RESEARCH]` | Investigation/analysis | "Analyze Mixtral vs DeepSeekMoE patterns" |
| `[REVIEW]` | Code/doc review | "Review forekit integration pathways" |
| `[ARCHIVE]` | Archival/preservation | "Extract DeepSeek script drafts" |
| `[CLEAN]` | Refactor/cleanup | "Merge journal/ into signal_bus/" |

---

## 4. Document Designation Legend

Used in doc frontmatter and docs/index.md:

| Designation | Meaning | Example Docs |
|-------------|---------|-------------|
| **Active Spec** | Authoritative for implementation | blueprint.md, ADR.md, curriculum.md |
| **Assessment** | Analysis of existing assets | variant_assessment.md, legacy_assessment.md |
| **Synthesis** | Consolidation of multiple sources | repo_synthesis.md, gap_analysis.md |
| **Reference** | Lookup, not governing design | 6w1hDocuments/, templates/ |
| **Workflow** | Process/progress tracking | TODO.md, proglog.md, PLAN.md |
| **Map** | Cross-reference/resource location | MODULE_LEGEND.md, RESOURCE_MAP.md, taxonomy_mapping.md |
| **Tutorial** | Educational/example code | examples/brain_compartments.md |
| **Investigation** | Research/framework review | forekit_investigation.md, moe_compatibility.md |
| **Benchmark** | Testable performance criteria | benchmarks/benchmark_spec.md |
| **Diff** | Architectural comparison | diffs/variant_comparison.md |
| **Pipeline** | Development workflow & milestones | development_pipeline.md |
| **Trail** | Activation/attribution audit | activation_trail.md |

---

## 5. Subpackage Status Codes

Used in RESOURCE_MAP.md and gap analysis:

| Code | Meaning |
|------|---------|
| `[DONE]` | Implemented with tests |
| `[STUB]` | Has code (prototype/skeleton) but not complete |
| `[EMPTY]` | Directory has only `__init__.py` |
| `[MISSING]` | Directory not yet created |
| `[PLANNED]` | In TODO.md but not started |

---

## 6. Interrogative Axis Codes

Short codes for the 7 6W1H axes:

| Axis | Code | Tier | Transformer Map | Variable |
|------|------|------|-----------------|----------|
| What | `WHT` | L1 | Query (Q) | X |
| Where | `WHR` | L1 | Key (K) | Y |
| When | `WHN` | L1 | Value (V) | Z |
| Why | `WHY` | L2 | V (catalyst) | Z |
| Who | `WHO` | L2 | Q (agent) | X |
| How | `HOW` | L2 | Attention & Output | § |
| Which | `WHC` | L2 | K (selection) | Y |

---

## 7. Compartment Short Codes

| Code | Compartment | Primary Axis | Curriculum Level |
|------|------------|-------------|-----------------|
| `BS` | Brainstem | (autonomic) | L0 |
| `OC` | Occipital | WHAT | L0 |
| `TH` | Thalamus | (gate) | L0 |
| `PA` | Parietal | WHERE | L1 |
| `TE` | Temporal | WHEN | L2 |
| `LI` | Limbic | WHY | L3 |
| `FR` | Frontal | HOW (plan) | L4 |
| `CE` | Cerebellar | HOW (refine) | L4 |
| `MB` | MotorBus | HOW (execute) | L5 |
