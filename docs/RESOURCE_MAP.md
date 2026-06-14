# Resource Map — Cross-Reference Index

**What this is:** A centralized map of every resource in the MAGI project — source code, configs, data, docs, legacy assets — with their location, designation, and relationship to other resources.

**Use this to answer:** "Where is X?" and "What depends on Y?"

---

## 1. Source Code Map

### Active Package (`src/magi/`)

| Subpackage | Files | Status | Spec Doc | Depends On |
|-----------|-------|--------|----------|------------|
| `magi` | `__init__.py`, `types.py` | [DONE] | — | config |
| `config` | `__init__.py` (paths), `configuration.py`, `regex/` (19 JSON) | [DONE] | blueprint.md | — |
| `variants` | `_registry.py`, `taxonomy_gpt.py`, `brain_moe.py`, `cognitive_bus.py` | [DONE] | variant_assessment.md | config, types |
| `model` | `modeling_hum_gpt.py` (700+ lines) | [DONE] — HumGPTModel + HumGPTForCausalLM, full compartment pipeline, MoE routing, save/load working | blueprint.md | config, compartments, moe, attention, output |
| `model/compartments/` | `base.py`, `brainstem.py`, `occipital.py`, `thalamus.py`, `parietal.py`, `temporal.py`, `limbic.py`, `frontal.py`, `cerebellar.py`, `motor.py` | [DONE] — 8 experts + MotorBus, all verified | examples/brain_compartments.md | model |
| `model/moe/` | `router.py`, `load_balancer.py`, `expert_registry.py` | [DONE] — 3-level routing (tag→connectome→trust), Mixtral aux loss, curriculum-gated activation | moe_compatibility.md | model, gating |
| `model/attention/` | `interrogative_attention.py`, `taxonomy_cross_attention.py`, `connectome_attention.py` | [DONE] — 6W1H axis bias, frozen taxonomy cross-attn, SC/FC-gated cross-compartment attn | cognitive_signal_bus.md | model |
| `model/output/` | `dpm_head.py` | [DONE] — DPMOutputHead + DPMSampler (D/P/M-gated) | cognitive_signal_bus.md | model |
| `gating` | `ryg_gate.py`, `sixw1h_router.py`, `l1_l2_gating.py`, `gate_logic.py` | [DONE] — RYGGate, SixW1HRouter, L1L2Gating, GateLogic/PTSDTracker | 6w1h_trust_engine.md, forekit_investigation.md | config, types |
| `trust` | `assertions.py`, `engine.py` | [STUB] | 6w1h_trust_engine.md | types |
| `engine` | `state_engine.py` | [STUB] | 6w1h_trust_engine.md | types |
| `signal_bus` | `cognitive_signal_bus.py`, `cycle_state.py`, `coaching.py`, `journal_capture.py`, `session_promoter.py` | [DONE] — 40 Hz cycle, 10 signal types, CoachInjector, JournalCapture | cognitive_signal_bus.md | gating |
| `memory` | `episodic_store.py`, `replay_buffer.py`, `consolidation.py`, `schema_extractor.py`, `sleep_scheduler.py` | [DONE] — trust-tagged cosine retrieval, REM/NREM replay, teacher-student consolidation | curriculum.md, differential_mode.md | model |
| `differential` | `prior_store.py`, `surprise.py`, `trust_updater.py` | [DONE] — EMA priors, surprise tracking, trust update W=λW+ασ | differential_mode.md | model, memory |
| `curriculum` | `__init__.py` only | [EMPTY] — deferred; curriculum logic is in train_base_v3.py + ExpertRegistry | curriculum.md | model, memory |
| `tokenization` | `interrogative_tokenizer.py` | [DONE] — spaCy POS/NER → 6W1H tags, 4096 vocab, causal WHY detection, OOV→UNK | blueprint.md | config |
| `grounding` | `__init__.py` only | [EMPTY] — deferred | differential_mode.md | config |
| `journal` | `__init__.py` only | [EMPTY] — merged into signal_bus/ | cognitive_signal_bus.md | signal_bus |
| `training` | `__init__.py` + `utils/` (20+ files) | [DONE] — Pre-existing pipeline: training_engine, train_with_unsloth, sixw1h_dataset_gen, GGUF conversion (7 files), evaluation, visualization | train_base_v3.py, train_with_curriculum.py | model, curriculum |
| `data` | `__init__.py` only | [EMPTY] — data pipeline is in scripts/tag_qa_datasets.py | tokenization |
| `scripts` | `smoke_test.py`, `train_with_curriculum.py`, `build_6w1h_dataset.py`, `tag_qa_datasets.py`, `train_base_v3.py`, `verify_checkpoint.py` | [DONE] — 6 scripts: verification, training, data pipeline, checkpointing | blueprint.md, gap_analysis.md | model, training, tokenization |
| `utils` | `runtime_logger.py`, `runtime_calculator.py` | [DONE] — RuntimeStats with auto-flush, RunRecord persistence, linear scaling estimates | — | — |

### Legacy Archives (`legacy/`)

| Directory | Key Files | Lineage | Status |
|-----------|----------|---------|--------|
| `legacy/src_000/magi/` | `human_cognitive_template.py` (950 lines), `hum_gpt.py` | src_000 (2025-05) | Archived reference |
| `legacy/src_000/magi/config/` | `uni_router_taxonomy.json` (2MB), `uni_router_state.json` (1.1MB), `connectome_mapping.json`, `gyr_schema.json`, `human_entity_card.json`, `journal_config.json`, `6w1h_signals.json` | Original configs | Archived |
| `legacy/src_001/magi/` | `dictgen/cognitive_signal_bus.py` (660 lines), `dictgen/level1_resolver.py`, `dictgen/level2_associator.py`, `config/schema_compiler.py` | src_001 (2025-05) | Archived reference |
| `legacy/src_001/playground/poc/core/` | `gate_logic.py`, `l1_l2_gating.py` | PoC tests | Archived reference |

### Origin Resources (`origin/`)

| Path | What | Use |
|------|------|-----|
| `origin/resources/core/` | `ryg_gate.py`, `gated_cross_attn.py`, `sixw1h_router.py`, `l1_l2_gating.py`, `taxonomy_gpt.py`, `think_cycle.py`, `signal_emitter.py`, `forekit_manager.py`, `coach_injector.py`, `conllu_reader.py` | Source for Phase 1-2 adaptations |
| `origin/resources/core/dict/` | `language_runner02.py` (749 lines), `level1_resolver.py`, `level2_associator.py` | REPL reference, Level 1/2 pipeline |
| `origin/resources/core/compiler/` | `schema_compiler.py` | Build artifact compiler |
| `origin/resources/core/gpt_tax/` | `ToolUseCoach.py`, `ToolUseGame.py`, `coach_signal.py` | Forekit/MCTS training |
| `origin/transformers_adding_a_new_model/` | HF cookiecutter template | Reference for model structure |
| `origin/DeepSeek*.md` | 3 DeepSeek conversation exports | Original architecture plans, script drafts |

### External Reference (`experiments/v003/`)

| Path | Key Files | Use |
|------|----------|-----|
| `/media/commander/Sandbox/Projects/experiments/versions/v003/src/core/` | `ryg_gate.py`, `sixw1h_router.py`, `gated_cross_attn.py`, `l1_l2_gating.py`, `gate_logic.py`, `taxonomy_gpt.py`, `think_cycle.py`, `omega_signal_bus.py`, `coach_injector.py`, `setup_journal.py`, `conllu_reader.py`, `session_promoter.py` | Source for Phase 1-2 adaptations (cleaner versions than origin/) |

---

## 2. Documentation Map

### By Designation (see MODULE_LEGEND.md §4)

**Active Specs** (authoritative for implementation):

| Doc | Key Content | Implements |
|-----|------------|------------|
| `ADR.md` | 4 architecture decisions | — |
| `abstract.md` | Academic abstract, 6 key innovations | — |
| `blueprint.md` | 22-subpackage tree, 4-layer stack, component catalog | All subpackages |
| `curriculum.md` | L0-L5 staging, biological→computational gap table | curriculum/, memory/ |
| `6w1h_trust_engine.md` | Dual-pass D/P/M, weight formula, G/Y/R thresholds | trust/, gating/ |
| `differential_mode.md` | PriorStore, SurpriseTracker, TrustUpdater | differential/ |
| `cognitive_signal_bus.md` | 40 Hz cycle, 8-state diagram, EMA, coaching | signal_bus/ |

**Assessment & Synthesis:**

| Doc | Content |
|-----|---------|
| `variant_assessment.md` | Alpha-Tax Transformer analysis |
| `legacy_assessment.md` | Origin resources inventory |
| `repo_synthesis.md` | Complete asset inventory, lineage map |
| `gap_analysis.md` | DeepSeek plans vs current state |
| `taxonomy_mapping.md` | uni_router × uni_router_state for fine-tuning |
| `diffs/variant_comparison.md` | Architectural diffs (28 features × 4 variants) |

**Workflow & Progress:**

| Doc | Content |
|-----|---------|
| `plans/PLAN.md` | Original 4-phase extraction plan |
| `plans/plans/serialized-puzzling-bengio.md` | Foundation & variant preservation plan (this session) |
| `PROJECT.md` | Project metadata, goals, milestones, open considerations |
| `TODO.md` | 10-phase task tracker (P0-P5, PX, PS, PU, PO) |
| `proglog.md` | Permanent append-only progress log |
| `development_pipeline.md` | Full pipeline with gates, benchmarks, milestones |
| `MODULE_LEGEND.md` | Namespace keys, phase codes, task types, doc designations |

**Maps & Indices:**

| Doc | Content |
|-----|---------|
| `index.md` | Documentation index (4 sections) |
| `RESOURCE_MAP.md` | This file — cross-reference of everything |
| `MODULE_LEGEND.md` | Standardized keys and legend |

**Reference (lookup only):**

| Path | Content |
|------|---------|
| `6w1hDocuments/6w1h Represent.txt` | ASTE 4-tier pipeline (front-facing reference) |
| `6w1hDocuments/6w1h Transformers.txt` | JSON schema: 6W1H → Transformer mapping |
| `6w1hDocuments/6w1h Insight.txt` | Recursive feedback and insight emergence |
| `6w1hDocuments/6w1h Citations.txt` | Industry alignment + dataset mapping |
| `6w1hDocuments/6w1h Abstractions.txt` | ASTE whitepaper |
| `examples/brain_compartments.md` | Python tutorial for 8 compartments |

**Investigations:**

| Doc | Content |
|-----|---------|
| `forekit_investigation.md` | Forekit framework review, integration pathways |
| `moe_compatibility.md` | (pending) MoE library analysis |

**Benchmarks:**

| Doc | Content |
|-----|---------|
| `benchmarks/benchmark_spec.md` | 21 benchmarks (B1-B21) across 6 categories |

**Specs (future — per 10 unformalized claims):**

| Doc | Content |
|-----|---------|
| `specs/vae_schema_extraction.md` | (planned) C7: VAE during NREM |
| `specs/7dim_attention_upgrade.md` | (planned) C10: 7-dim tensor upgrade |
| `specs/bi_hemispheric.md` | (planned) C5: Bi-hemispheric shared space |
| `specs/dpm_training.md` | (planned) C6: DPM training strategy |
| `specs/compositional_binding.md` | (planned) C9: Compositional triples |
| `specs/activation_trail.md` | This file — planned location for activation trail spec |

---

## 3. Data Map

| Path | Size | Content | Used By |
|------|------|---------|---------|
| `data/taxonomy/uni_router.json` | 2.0MB | 435-node taxonomy | taxonomy_gpt, hum_gpt |
| `data/taxonomy/uni_router_state.json` | 1.1MB | Domain intersection weights | hum_gpt, training |
| `legacy/src_000/magi/config/default/connectome_mapping.json` | — | SC/FC compartment connectivity | brain_moe, hum_gpt |
| `legacy/src_000/magi/config/default/gyr_schema.json` | — | G/Y/R gate schema | gating |
| `legacy/src_000/magi/config/default/6w1h_signals.json` | 4KB | Per-axis signal defaults | signal_bus |
| `legacy/src_000/magi/config/default/human_entity_card.json` | — | Entity config template | brain_moe |
| `origin/resources/core/conllu_reader.py` (reads UD-EWT) | — | POS/morphology data | trust (A_M assertion) |

---

## 4. Config Map

| Path | Content | Used By |
|------|---------|---------|
| `configs/presets/tiny.yaml` | Full hyperparams (~18M model) | HumGPTConfig |
| `configs/presets/small.yaml` | (planned) ~50M | — |
| `configs/presets/base.yaml` | (planned) ~150M | — |
| `configs/curriculum/default_curriculum.yaml` | (planned) Level unlock config | CurriculumController |
| `pyproject.toml` | Package metadata, deps, tool configs | pip/poetry |

---

## 5. Dependency Graph (Key Edges)

```
config/__init__.py (paths)
  └──► ALL modules import paths from here

types.py
  └──► trust/, engine/, gating/, model/, variants/, signal_bus/, curriculum/ import enums

configuration.py
  └──► model/modeling_hum_gpt.py, scripts/*, training/

gating/ (Phase 1)
  └──► model/moe/, model/attention/, signal_bus/

model/compartments/ (Phase 3)
  └──► model/modeling_hum_gpt.py, model/moe/

signal_bus/ (Phase 2)
  └──► journal/, training/, scripts/

memory/ (Phase 4)
  └──► training/, scripts/

variants/ (standalone)
  └──► No canonical model deps (by design)
```
