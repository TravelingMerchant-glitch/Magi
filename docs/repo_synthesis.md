# Repo Synthesis & Unified Layout Plan

**Date:** 2026-06-14  
**Status:** Planning — for discussion and decision  
**Scope:** All discovered assets across Magi repo, dictgen build, experiments/v003, DeepSeek exports, origin resources

---

## 1. Complete Asset Inventory

### 1.1 Magi Repo (`/home/commander/Desktop/Magi/`)

#### Source Variants

| Directory | What It Is | Lines (approx) | Status |
|---|---|---|---|
| **`src/000/magi/`** | Original monolith: `human_cognitive_template.py` (954 lines), `hum_gpt.py`, `journal/journal.py` | ~1,200 | **Predecessor** — 8-compartment MoE, G/Y/R coaching, developmental gestation. Pre-6W1H integration. |
| **`src/001/magi/`** | dictgen variant: `cognitive_signal_bus.py` (660 lines — full 8-compartment bus with tick() stubbed), `level1_resolver.py`, `level2_associator.py`, `omega_signal_bus.py`, `schema_compiler.py`, `language_runner.py`, `journal/journal.py`, `train/` (markov_morph_engine, grammar_constraint_engine, dynamic_parse_validator, xp_calculator), `variants/taxonomy_gpt-v1.1-Gates.py` (548 lines), `variants/taxonomy_gpt-v1-Freeflow.py` | ~3,500 | **Working variant** — has the full cognitive signal bus, taxonomy GPT variants, training modules |
| **`src/001/playground/storygen/`** | Story/narrative generator system: `generator.py`, `narrative_generator.py`, `cascade_engine.py`, `bloom_mapper.py`, `dict_qa_generator.py`, `ling_core.py`, `ling_projection.py`, `domain_registry.py`, `quiz_binder.py`, `unas_filler.py`, `pt_rung.py`, `relevance_scorer.py`, `context_linter.py`, `dict_enricher.py`, and more | ~4,000+ | **Application layer** — English curriculum game, quiz generation, narrative cascade, NCEA matrix |
| **`src/001/playground/poc/`** | POC experiments: `final_experiments.py`, `runtime_generation.py`, `taxonomy_adapter.py`, `gate_logic.py`, `l1_l2_gating.py`, `signal_emitter.py`, `forekit_manager.py`, `setup_environment.py` | ~1,500 | **POC** — taxonomy adapter, gate logic (duplicate of experiments/v003), signal emitter |
| **`src/magi/`** | **New staged package** — 22 subpackages with only `__init__.py` stubs + prototype engines (`engine/state_engine.py`, `trust/engine.py`, `trust/assertions.py`) + legacy config docs + regex JSON kit | ~500 | **Planned structure** — empty shell awaiting implementation |

#### Config & Data

| Path | Content |
|---|---|
| `src/magi/config/regex/` | 19 JSON files: 6W1H indices, GYR coaching schema, uni_router snapshot, linguistic hierarchies, English composition |
| `src/magi/config/` | `uni_router_taxonomy_read_log.md` (2114 lines), `uni_router_taxonomy_README.md` (953 lines) |
| `src/000/magi/config/default/` | `uni_router_taxonomy.json` (308KB canonical), `uni_router_state.json` (1.1MB runtime state) |
| `docs/` | 12 spec docs: ADR, abstract, blueprint, curriculum, 6w1h_trust_engine, cognitive_signal_bus, differential_mode, legacy_assessment, variant_assessment, PROJECT, PLAN, TODO |
| `docs/6w1hDocuments/` | 5 theory documents: 6W1H Insight, Abstractions (ASTE whitepaper), Transformers (JSON schema), Citations, Represent |
| `docs/templates/` | 5 templates: PLAN, PROJECT, TODO, SPEC (blueprint), ABSTRACT |
| `origin/` | DeepSeek exports (3 files), packaged dictgen build, JSON resources repo |

#### Root Files

| File | Status |
|---|---|
| `pyproject.toml` | **Populated** — Magi project with real deps, tool configs |
| `TODO.md` | **Populated** — 6-phase implementation plan (50+ items) |
| `README.md` | Missing — needs creation |

### 1.2 Experiments Repo (`/media/commander/Sandbox/Projects/experiments/`)

| Directory | What It Is | Key Modules |
|---|---|---|
| **`versions/v003/src/core/`** | Working Alpha-Tax Transformer pipeline | `taxonomy_gpt.py` (312 lines), `think_cycle.py` (402 lines), `ryg_gate.py` (174 lines), `sixw1h_router.py` (110 lines), `gated_cross_attn.py` (108 lines), `l1_l2_gating.py` (301 lines), `gate_logic.py` (323 lines), `omega_signal_bus.py`, `intent_router.py`, `taxonomy_adapter.py`, `runtime_generation.py`, `forekit_manager.py`, `signal_emitter.py`, `knowledge_graph.py`, `entity.py`, `relation.py`, `onboarder.py`, `provisions_catalog.py` |
| **`versions/v003/src/core/dict/`** | Dictionary pipeline | `level1_resolver.py`, `level2_associator.py`, `language_runner.py`, `language_runner02.py` (749 lines — full REPL) |
| **`versions/v003/src/core/compiler/`** | Schema compiler | `schema_compiler.py` |
| **`versions/v003/src/core/gpt_tax/`** | Game + training system | `GPTTaxGame.py`, `GPTTaxLogic.py`, `coach_signal.py`, `think_block.py`, `grade.py`, `trainer.py`, `battle.py`, `ToolUseCoach.py`, `ToolUseGame.py`, `evolution_compiler.py`, `export.py`, `forekit_session.py`, `activation_tracer.py` |
| **`versions/v003/src/core/taxonomy/`** | 7-level linguistic parser | `models.py`, `loader.py`, `level1_graphology.py` through `level7_discourse.py` |
| **`versions/v003/src/core/storygen/`** | Story generation | `generator.py`, `narrative_generator.py`, `question.py`, `journal.py`, `project_stories.py`, `level_spawner.py`, `uni_journal.py` |
| **`versions/v003/src/utils/journal/`** | Journal infrastructure | `setup_journal.py` (916 lines), `coach_injector.py`, `emitters.py`, `context_slice.py` |
| **`versions/v003/src/utils/train/`** | Training utilities | `gap_analyzer_02.py`, `session_promoter.py`, `training_loop.py`, `tool_orchestrator.py`, `tool_executor.py`, `xp_calculator.py` |
| **`versions/v003/src/core/conllu_reader.py`** | POS/morphology from UD-EWT | Word→UPOS, lemma→UPOS, word→morphological features |
| **`versions/v003/src/parser.py`** | 7-level LinguisticParser | `.think()`, `.get_intent()`, `.extract_entities()` |
| **`versions/v003/build/`** | Compiled build artifacts | `node_hvs.pt`, `attn_tensors.json`, `gate_index.json`, etc. |
| **`versions/v003/docs/`** | Architecture docs | `CONTEXT_ASSEMBLY.md`, proposals (transformer_taxonomy, response_assembler, 6w1h-steps), templates, readme docs |
| **`versions/v003/project_policy.json`** | Project policy | UUID-anchored, module checklists, changelog path |

### 1.3 dictgen-0.1.0.dev0 Build (tar.gz)

A **packaged proof** — demonstrates the pipeline works as an installable Python package:
- `level1_resolver.py`, `level2_associator.py`, `language_runner.py`
- `omega_signal_bus.py`, `schema_compiler.py`, `knowledge_graph.py`, `entity.py`, `relation.py`, `intent_router.py`
- Vendored NLTK + spaCy subsets
- 100K-entry Webster's dictionary
- Config paths system
- Build artifacts (used at runtime, not compiled during install)

**Key insight:** This build proves the Level 1 (dictionary → taxonomy → 6W1H axis assignment → dependency-gated routing pathway) works end-to-end with no ML component. The Level system (`:1` / `:2` in REPL) switches between dictionary-only and +6W1H association modes.

---

## 2. Lineage Map

```
                      dictgen-0.1.0.dev0 (Apr 2025)
                      ┌─ pip installable package
                      ┌─ Level1Resolver + Level2Associator + LanguageRunner
                      ┌─ OmegaSignalBus + SchemaCompiler
                      ┌─ 100K dictionary, build artifacts
                      │
                      ├─→ Magi src/001/magi/dictgen/ (May 2025)
                      │     ┌─ cognitive_signal_bus.py (660 lines)
                      │     ┌─ 8 brain compartments, 40 Hz cycle, G/Y/R coaching
                      │     ┌─ taxonomy GPT variants (v1.1-Gates, v1-Freeflow)
                      │     ┌─ training modules (Markov morph, grammar constraint)
                      │     ┌─ journal/journal.py
                      │
                      ├─→ Magi src/001/playground/ (May 2025)
                      │     ┌─ storygen: narrative lesson engine
                      │     ┌─ poc: taxonomy adapter, gate logic, L1L2 gating
                      │     ┌─ forekit sessions
                      │
                      ├─→ experiments/v003/ (May-Jun 2025)
                      │     ┌─ Alpha-Tax Transformer v2
                      │     ┌─ TaxonomyGPT + ThinkCycle + RYGGate + SixW1HRouter
                      │     ┌─ CoachInjector + SessionPromoter + JournalCapture
                      │     ┌─ CoNLLUReader + GapAnalyzer02
                      │     ┌─ Full REPL with :think :gap :steps
                      │     ┌─ ELC guide-integrated mission system
                      │     ┌─ 9-phase Lang Game roadmap (Project_Lang_game.md)
                      │
                      ├─→ Magi src/000/magi/ (May 2025)
                      │     ┌─ human_cognitive_template.py (954 lines)
                      │     ┌─ 8 compartments, G/Y/R coaching, gestation
                      │     ┌─ hum_gpt.py
                      │
          ┌───────────┴───────────┐
          │                       │
          ▼                       ▼
DeepSeek Convo (May 2026)    Magi src/magi/ (Jun 2026)
  HUM-GPT × 6W1H              NEW staged package
  ADR + abstract + blueprint  22 subpackages (stubs)
  Curriculum L0-L5            Prototype engines placed
  Trust engine spec           Docs extracted from export
  Phased TODO (50+ items)     Regex JSON kit moved
```

---

## 3. What Goes Where — Proposed Final Layout

### Principle: One source root, clean separation

```
magi/                              # repo root
├── pyproject.toml                 # Poetry build + deps
├── README.md                      # (to create)
├── TODO.md                        # Phased implementation plan
│
├── docs/                          # Architecture & planning (NOT code)
│   ├── ADR.md                     # Architecture Decision Record
│   ├── abstract.md                # HUM-GPT × 6W1H abstract
│   ├── blueprint.md               # Full architecture spec
│   ├── curriculum.md              # L0-L5 developmental staging
│   ├── 6w1h_trust_engine.md       # Trust-gated engine spec
│   ├── cognitive_signal_bus.md    # 40 Hz cycle spec
│   ├── differential_mode.md       # Predictive coding spec
│   ├── legacy_assessment.md       # Legacy asset inventory & paths
│   ├── variant_assessment.md      # v003 variant analysis
│   ├── PROJECT.md                 # Project overview (machine-parseable)
│   ├── 6w1hDocuments/             # 6W1H theory (5 docs)
│   ├── templates/                 # Document templates
│   ├── plans/                     # Detailed plans
│   └── refs/                      # External references
│
├── configs/                        # YAML/JSON config presets
│   ├── presets/                   # tiny.yaml, small.yaml, base.yaml
│   ├── curriculum/                # default_curriculum.yaml, accelerated_curriculum.yaml
│   └── anatomical_grounding.json
│
├── src/magi/                       # ← THE package. Single source of current code.
│   ├── __init__.py
│   ├── config/                    # Configuration dataclasses + compiled artifacts
│   │   ├── configuration.py       # HumGPTConfig (HF PretrainedConfig)
│   │   ├── compartment_spec.py    # CompartmentSpec
│   │   ├── curriculum_config.py   # CurriculumConfig
│   │   ├── differential_config.py # DifferentialConfig
│   │   ├── replay_config.py       # ReplayConfig
│   │   ├── presets.py             # config_tiny(), config_small(), config_base()
│   │   ├── schema_compiler.py     # ← FROM dictgen/v003 — compile taxonomy→build
│   │   └── regex/                 # ← FROM origin/resources/ — classifier JSON kit
│   │
│   ├── tokenization/              # Interrogative tokenizer
│   │   ├── interrogative_tokenizer.py
│   │   ├── wh_lexicon.py          # WH word patterns
│   │   ├── tag_vocab.py           # INTERROGATIVE_TAGS, TAG_TO_COMPARTMENT
│   │   └── data_collator.py
│   │
│   ├── model/                     # HUM-GPT model
│   │   ├── modeling_hum_gpt.py    # HumGPTModel + HumGPTForCausalLM
│   │   ├── compartments/          # 8 brain experts
│   │   │   ├── base.py, occipital.py, brainstem.py, thalamus.py
│   │   │   ├── temporal.py, parietal.py, limbic.py, frontal.py
│   │   │   ├── cerebellar.py, motor.py
│   │   ├── moe/                   # MoE routing
│   │   │   ├── router.py, load_balancer.py, expert_registry.py
│   │   ├── attention/             # Attention mechanisms
│   │   │   ├── interrogative_attention.py   # Q/K/V by 6W1H
│   │   │   └── connectome_attention.py     # FrontalRouter cross-compartment
│   │   └── output/                # Output heads
│   │       ├── dpm_head.py, sampling.py
│   │
│   ├── memory/                    # Episodic store + replay consolidation
│   │   ├── episodic_store.py      # TemporalExpert pattern buffer
│   │   ├── replay_buffer.py       # REM/NREM sampling
│   │   ├── consolidation.py       # Teacher-student replay training
│   │   ├── schema_extractor.py    # VAE-based schema extraction
│   │   └── sleep_scheduler.py
│   │
│   ├── differential/              # Predictive coding
│   │   ├── prior_store.py, surprise.py, trust_updater.py
│   │
│   ├── curriculum/                # Developmental staging
│   │   ├── interrogative_stack.py # 6W1H progression tracker
│   │   ├── controller.py          # CurriculumController
│   │   ├── metrics.py             # Advancement metrics
│   │   └── critical_period.py     # Freeze/thaw plasticity windows
│   │
│   ├── trust/                     # Trust-gated axiomatic engine
│   │   ├── assertions.py          # ✅ AssertionResult + TrustSignature
│   │   └── engine.py              # ✅ TrustGatedAxiomaticEngine
│   │
│   ├── engine/                    # Deterministic state engine
│   │   └── state_engine.py        # ✅ X→Y→Z→§→X'
│   │
│   ├── signal_bus/                # 40 Hz cognitive signal bus
│   │   ├── cognitive_signal_bus.py
│   │   ├── cycle_state.py         # InferenceCycleState enum
│   │   ├── coaching.py            # CoachingSignal, GateGrade, PTGap
│   │   └── omega_signal_bus.py    # ← FROM dictgen/v003 — working EMA bus
│   │
│   ├── grounding/                 # Anatomical invariants
│   │   ├── anatomical.py, domain_resolver.py
│   │
│   ├── journal/                   # Structured logging
│   │   ├── journal_capture.py     # ← FROM v003 setup_journal.py — adapt
│   │   ├── pt_gap_tracker.py
│   │   ├── coach_injector.py      # ← FROM v003 — oral_verb_map coaching
│   │   ├── context_slice.py       # ← FROM v003 — JSONL context window
│   │   └── emitters.py            # ← FROM v003 — emitter factory
│   │
│   ├── training/                  # Training infrastructure
│   │   ├── live_compactor.py      # Importance-based pruning with rollback
│   │   ├── unsloth_wrapper.py     # FastLanguageModel wrapper
│   │   ├── session_promoter.py    # ← FROM v003 — G-gate→alias_map promotion
│   │   └── xp_calculator.py       # ← FROM src/001 — player progression
│   │
│   ├── data/                      # Datasets
│   │   └── curriculum_dataset.py
│   │
│   ├── gating/                    # ← NEW — R/Y/G gate logic (v003-style)
│   │   ├── ryg_gate.py            # ← FROM v003 — RYGGate, GateState
│   │   ├── sixw1h_router.py       # ← FROM v003 — L1/L2 candidate gating
│   │   ├── l1_l2_gating.py        # ← FROM v003 — hierarchical gating
│   │   └── gate_logic.py          # ← FROM v003 — G/Y/R + PTSDTracker
│   │
│   └── utils/                     # Utilities
│       ├── ema_tracker.py, circadian.py, checkpointing.py
│
├── scripts/                        # Entry points
│   ├── train_with_curriculum.py
│   ├── train_hum_gpt.py
│   ├── eval_interrogative.py
│   └── interrogative_loop.py
│
├── tests/                          # Test suite
│   ├── test_config.py, test_tokenizer.py, test_compartments.py
│   ├── test_curriculum.py, test_replay.py, test_differential.py
│   ├── test_trust.py, test_gating.py
│   └── test_integration.py
│
├── notebooks/                      # Analysis notebooks
│   └── 01_interrogative_tokenizer.ipynb ...
│
├── legacy/                         # ← ARCHIVED predecessors (read-only reference)
│   ├── src_000/                    # human_cognitive_template.py + hum_gpt.py
│   ├── src_001/                    # dictgen variant + storygen + playground
│   │   ├── magi/dictgen/           # cognitive_signal_bus.py, level1_resolver, ...
│   │   ├── magi/train/             # markov_morph_engine, grammar_constraint
│   │   ├── magi/variants/          # taxonomy_gpt-v1.1-Gates, v1-Freeflow
│   │   └── playground/             # storygen, poc
│   └── experiments_v003/           # Alpha-Tax Transformer snapshot
│       └── src/core/               # ryg_gate, sixw1h_router, taxonomy_gpt, ...
│
└── origin/                          # Raw source materials (keep for provenance)
    ├── DeepSeek-*.md                # Conversation exports
    ├── dictgen-0.1.0.dev0.tar.gz    # Original build
    ├── resources/                   # Empty now (JSONs moved to regex/)
    ├── mag-init.py, bash_6w1h.json, system_signals.json
    └── transformers_adding_a_new_model/  # HF template
```

---

## 4. Architectural Shifts Required

### Shift 1: Repository Unification

**Current problem:** Code is scattered across three locations (Magi repo, experiments repo, dictgen tar) with overlapping and duplicated modules. `gate_logic.py` exists in both Magi `src/001/playground/poc/` and experiments `v003/src/core/`. `schema_compiler.py` exists in dictgen tar, Magi `src/001/`, and experiments `v003/src/core/compiler/`.

**Decision:** The Magi repo (`/home/commander/Desktop/Magi/`) becomes the **single source of truth**. The experiments repo (`/media/commander/Sandbox/Projects/experiments/`) is treated as a **development sandbox** — reference material, not the build target. All working modules are copied (not moved) into `legacy/` for reference. The best version of each module is adapted into `src/magi/`.

**Module version selection** (which variant to adapt from):

| Module | Best Source | Why |
|---|---|---|
| `ryg_gate.py` | experiments/v003 | Cleaner API, `GateState` dataclass, `propagate_g_lock()` |
| `sixw1h_router.py` | experiments/v003 | `numpy`-based, doubt escalation, `default_axis_ids()` |
| `gated_cross_attn.py` | experiments/v003 | Complete with axis_bias + gate_mask + contrib_bias injection |
| `l1_l2_gating.py` | experiments/v003 | `L1L2Gating` + `AttributeGrounding` — physics-bounded |
| `gate_logic.py` | experiments/v003 | `GateLogic` + `PTSDTracker` — more complete |
| `setup_journal.py` | experiments/v003 | 916-line production journal with session isolation |
| `coach_injector.py` | experiments/v003 | 9-state coaching from `oral_verb_map` |
| `session_promoter.py` | experiments/v003 | G-gate promotion to alias_map |
| `cognitive_signal_bus.py` | Magi src/001 | 660 lines — 8 compartments with complete `tick()` stubbed |
| `taxonomy_gpt-v1.1-Gates.py` | Magi src/001 | Gate-integrated generative model (548 lines) |
| `schema_compiler.py` | experiments/v003 | Most recent — produces all 7 build artifacts |
| `level1_resolver.py` | experiments/v003 | Dictionary-backed with 6W1H dependency-gated routing |
| `level2_associator.py` | experiments/v003 | Cross-ref + taxonomy-link + think_trace |
| `omega_signal_bus.py` | dictgen build | Original working 197-line implementation |
| `conllu_reader.py` | experiments/v003 | UD-EWT POS/morphology lookup |
| `think_cycle.py` | experiments/v003 | 9-step inference orchestrator |
| `markov_morph_engine.py` | Magi src/001 | Training module — no equivalent in v003 |
| `grammar_constraint_engine.py` | Magi src/001 | Training module — no equivalent in v003 |

### Shift 2: From 7 Flat Axes to Hierarchical L1/L2 Gating

**Current problem:** The HUM-GPT prototypes (both DeepSeek `train_with_curriculum.py` and early `cognitive_signal_bus.py`) treat the 7 6W1H axes as **equal-weight flat channels**. The 6W1H documents and the v003 `sixw1h_router.py` prove this is architecturally wrong.

**The fix** (already implemented in v003):
1. L1 axes (WHAT, WHERE, WHEN) — unconditional, always scored
2. L2 axes (WHY, WHO, HOW, WHICH) — **gated by L1 confidence** via sigmoid: `l2_score *= sigmoid(l1_product - threshold)`
3. Doubt escalation: `doubt > 0.5 → require 2+ L1 grounded`, `doubt > 0.8 → block all L2`

**What changes:** The `InterrogativeAttention` module must implement `SixW1HRouter.route()` logic, not just 7 equal slices. The signal bus `doubt_coefficient` must propagate into the router before L2 scoring.

### Shift 3: Taxonomy as Hard Prior, Not Learned

**Current problem:** The DeepSeek `train_with_curriculum.py` and early variants use learned cross-attention to taxonomy nodes. The proposal doc explicitly identifies this as a gap: "free learned attention can hallucinate."

**The fix** (already implemented in v003 `AttributeGatedCrossAttention`):
1. `axis_bias` — injected from pre-computed `attn_tensors[node, 7]`, NOT learned
2. `gate_mask` — hard -inf for RED nodes, NOT soft-weighted
3. `contrib_bias` — explicit +bias from `contributes_to` graph, NOT learned
4. `attribute_mask` — only nodes with matching `attribute_potentials` are candidates

**What changes:** The model's cross-attention to taxonomy nodes must accept these three frozen bias signals. The `MoE Router` must respect `gate_mask` and `contrib_bias` as hard constraints.

### Shift 4: 6W1H Grounding — What Prior Attempts Got Wrong

The 6W1H documents (particularly the ASTE whitepaper in `6w1h Abstractions.txt`) define the correct architecture:

1. **The 4-tier pipeline is ontological, not configurable:**
   - `Constant: 0` (What/Who → X → Q) — Identity MUST come first
   - `Argument: 1` (Where/Which → Y → K) — Boundary MUST come second
   - `Potential: n` (When/Why → Z → V) — Catalyst MUST come third
   - `Transformation: i` (How → §) — Operator MUST come last

2. **The dependency order is fixed by logic, not choice:**
   You cannot have a mechanism (How) without first knowing what object (What) you are transforming.

3. **The grounding floor is physical constants:**
   The recursion bottoms out at nodes with real units (hertz, decibels, meters, joules, kilograms). You cannot recurse past a measurement.

**What prior attempts got wrong:**
- Treating 7 axes as equal channels (violates dependency hierarchy)
- Learning attention to taxonomy nodes (violates "taxonomy first" principle)
- No doubt propagation from signal bus to router (violates L1→L2 gating)
- No attribute-key convergence detection (misses cross-domain meaning equivalence)

### Shift 5: Level System as User-Facing Architecture

The `:1` / `:2` REPL levels in the dictgen variants are not just debug switches — they are the **user-facing expression of the curriculum**:

- **Level 1** (`:1`): Dictionary only — Level1Resolver → taxonomy node matching → coherent definitions. No ML. The system can already produce useful, grounded responses from a 100K-entry dictionary + 435-node taxonomy.
- **Level 2** (`:2`): +6W1H associations — Level2Associator → think_trace → cross-entity relationship graph. Still no ML. The system shows its reasoning.

These levels should be preserved and extended as the **foundation of the curriculum L0-L2**:
- L0 (Sensorimotor) = Level 1 in REPL = dictionary + taxonomy, no ML
- L1 (Spatial) = Level 1 + ParietalExpert active
- L2 (Episodic) = Level 2 in REPL + TemporalExpert storing patterns

The REPL is not a dev tool — it's the **canonical interface** to the system's reasoning.

---

## 5. Venv & Repo Map

### Constraint

The user noted: "no plans for venv asserted/documented yet, toml is a placeholder." We now have a populated `pyproject.toml` with real deps. The venv strategy needs to account for:

1. **Two repos** (Magi as build target, experiments as reference sandbox) — do they share a venv?
2. **Unsloth** — optional, CUDA-dependent, installs separately
3. **PyTorch** — platform-specific (CUDA vs CPU)
4. **The experiments repo** has its own `pyproject.toml` and `requirements.txt`

### Recommendation

```
Magi repo (build target):
  .venv/                          # Poetry-managed, Python 3.11+
    ├── torch (CUDA or CPU)
    ├── transformers, accelerate, datasets, peft, bitsandbytes
    ├── structlog, pyyaml
    └── [optional] unsloth, faiss, deepspeed, wandb

Experiments repo (reference sandbox):
  Own venv OR use Magi venv via PYTHONPATH
  → Decision: use Magi venv + PYTHONPATH for experiments access
  → experiments is READ-ONLY reference; no new development there
```

**Single venv approach:**
- One Poetry venv at Magi repo root
- Experiments repo modules importable by adding to PYTHONPATH
- Avoids dependency duplication between the two repos
- The experiments repo has no installable package structure anyway

---

## 6. Connection to DeepSeek-Derived Plan

The deepseek exports contain a phased TODO (Phase 0-5, 12 weeks) that we've already extracted into `TODO.md`. This plan should NOT be abandoned. However, the discovery of the working v003 variant means we should **reorder**:

### Original DeepSeek Order
```
Phase 0: Foundation (configs, tokenizer, trust engine) — Week 1-2
Phase 1: Model Core (8 compartments, MoE, attention) — Week 3-4
Phase 2: Memory & Consolidation — Week 5-6
Phase 3: Differential & Trust — Week 7
Phase 4: Curriculum & Signal Bus — Week 8-9
Phase 5: Training & Compaction — Week 10-12
```

### Recommended Reorder (accounting for what already exists)

```
Phase 0: Foundation — Week 1-2  [KEEP — schema_compiler, tokenizer, configs]
  ✅ Schema compiler exists (adapt from v003)
  ✅ Config dataclasses specified
  → Implement interrogative tokenizer (adapt Level1Resolver pattern)
  → Wire trust engine prototypes into gating module

Phase 0.5: Gating Infrastructure — Week 2-3  [NEW — adapt existing v003 modules]
  → Adapt ryg_gate.py, sixw1h_router.py, l1_l2_gating.py into src/magi/gating/
  → Adapt coach_injector.py, session_promoter.py into src/magi/journal/, src/magi/training/
  → Adapt setup_journal.py into src/magi/journal/journal_capture.py
  → Adapt conllu_reader.py for morphological assertion (A_M) data

Phase 1: Signal Bus & REPl — Week 3-4  [REORDERED — bus before model]
  → Adapt omega_signal_bus.py into src/magi/signal_bus/
  → Implement cognitive_signal_bus.py tick() from src/001 blueprint
  → Build REPL interface (adapt language_runner02.py pattern)
  → Integration test: Level1 → Level2 → ThinkCycle → SignalBus

Phase 2: Model Core — Week 4-6  [KEEP — but informed by TaxonomyGPT]
  → Implement BaseCompartment + 8 experts
  → Implement AttributeGatedCrossAttention (adapt from v003)
  → Implement MoE Router with gate_mask + axis_bias
  → Implement HumGPTForCausalLM

Phase 3-5: Memory, Differential, Curriculum, Training — Week 6-12  [KEEP]
  → As originally planned, with v003 reference implementations informing design
```

---

## 7. What to Do Next — Staged Actions

### Immediate (this session)
- [x] Inventory complete
- [x] Lineage mapped
- [x] Layout proposed
- [ ] Move `src/000/` and `src/001/` into `legacy/`
- [ ] Copy best versions of v003 modules into `src/magi/` subpackages
- [ ] Create `src/magi/gating/` package

### Short-term (next session)
- [ ] Adapt `ryg_gate.py` → `src/magi/gating/ryg_gate.py`
- [ ] Adapt `sixw1h_router.py` → `src/magi/gating/sixw1h_router.py`
- [ ] Adapt `schema_compiler.py` → `src/magi/config/schema_compiler.py`
- [ ] Adapt `omega_signal_bus.py` → `src/magi/signal_bus/omega_signal_bus.py`
- [ ] Adapt `coach_injector.py` → `src/magi/journal/coach_injector.py`
- [ ] Adapt `setup_journal.py` → `src/magi/journal/journal_capture.py`
- [ ] Create `README.md`

### Medium-term
- [ ] Implement `cognitive_signal_bus.py` tick() from src/001 blueprint
- [ ] Build REPL interface
- [ ] Wire end-to-end: query → L1 resolve → L2 associate → RYG gate → signal bus → coach → journal
- [ ] Integration test

---

## 8. Open Decisions

| # | Decision | Options | Recommendation |
|---|---|---|---|
| D1 | Single repo vs keep experiments separate | A: Magi only, archive experiments. B: Maintain both. | **A** — experiments is a mess, acknowledged by user. Keep as read-only reference in `legacy/experiments_v003/`. |
| D2 | Venv strategy | A: Single Poetry venv at Magi root. B: Separate venvs per variant. | **A** — simpler, the experiments repo has no package structure to isolate. |
| D3 | Package name | `magi` vs `hum_gpt` vs `nl_nn` | **`magi`** — already in pyproject.toml, matches repo name, unique on PyPI. |
| D4 | `src/` layout | A: `src/magi/` (single package). B: `src/magi/` + `src/hum_gpt/` (multi-package). | **A** — single package, clean separation via subpackages. |
| D5 | Legacy archive | A: Move to `legacy/`. B: Keep in `src/000/`, `src/001/`. | **A** — clean separation between active code and reference material. |
| D6 | Level system preservation | A: Keep `:1`/`:2` REPL as canonical interface. B: Replace with HF Trainer CLI. | **A** — the REPL is the architecture's user-facing expression. HF Trainer is the training backend. |
