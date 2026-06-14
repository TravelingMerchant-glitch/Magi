# Magi Documentation Index

This index routes all documentation by category and status. Documents marked **active** are authoritative for implementation. Documents marked **reference** are preserved for context but do not govern current design.

---

## Active Specifications

These documents define the HUM-GPT × 6W1H architecture. They are the source of truth for implementation.

| Document | Description | Status |
|----------|-------------|--------|
| [blueprint.md](blueprint.md) | Full architecture blueprint — 4-layer stack, 22 subpackages, component catalog, dependency map, quality attributes | Active |
| [ADR.md](ADR.md) | Architecture Decision Record — 4 decisions: dual-system, 6W1H grounding, trust-gated forward pass, MoE approach | Active |
| [abstract.md](abstract.md) | Academic abstract with data flow diagram, key innovations, advantages, open challenges | Active |
| [curriculum.md](curriculum.md) | L0–L5 developmental staging — 5-level interrogative curriculum with compartment unlocking, metrics, sleep scheduling | Active |
| [6w1h_trust_engine.md](6w1h_trust_engine.md) | Trust-gated axiomatic engine — dual-pass D/P/M assertions, weight accumulation formula, G/Y/R thresholds | Active |
| [differential_mode.md](differential_mode.md) | Differential predictive coding — PriorStore, SurpriseTracker, TrustUpdater per compartment | Active |
| [cognitive_signal_bus.md](cognitive_signal_bus.md) | 40 Hz inference cycle — 8-state diagram, EMA signal tracking, coaching signal emission, fast balance loop | Active |

---

## Assessment & Synthesis

These documents analyze predecessor code and synthesize findings. They inform the active specs but are not specifications themselves.

| Document | Description |
|----------|-------------|
| [repo_synthesis.md](repo_synthesis.md) | Complete asset inventory across all locations (Magi, experiments/v003, dictgen), lineage map, proposed layout, 5 architectural shifts, 6 open decisions |
| [variant_assessment.md](variant_assessment.md) | Deep analysis of Alpha-Tax Transformer variant (TaxonomyGPT, ThinkCycle, CoNLLUReader, LanguageRunner02), missing modules list, full assembled architecture, integration pathways |
| [legacy_assessment.md](legacy_assessment.md) | Inventory of origin resources (19 JSON kits, legacy config, dictgen-0.1.0.dev0 build) with integration pathways — what to reuse, adapt, or rebuild |
| [legacy_dictgen_system.md](legacy_dictgen_system.md) | Pre-transformer 6W1H dictgen CLI — Level 1/2 pipeline, think cycle, association graph, comparison with MAGI, iteration pathways |
| [taxonomy_mapping.md](taxonomy_mapping.md) | uni_router_taxonomy.json × uni_router_state.json — attribute potential grounding, compartment assignment, domain intersection weights, build artifacts, fine-tuning pipeline integration |
| [diffs/variant_comparison.md](diffs/variant_comparison.md) | Preemptive architectural diffs between all 3 preserved variants and the canonical model — feature matrix, key architectural diffs, adaptation priority, contribution summary |
| [benchmarks/benchmark_spec.md](benchmarks/benchmark_spec.md) | 21 benchmark specifications: common (B1-B4), 6W1H-specific (B5-B10), compartment-specific (B11-B13), 40 Hz cycle (B14-B16), taxonomy mapping (B17-B19), dataset mapping (B20-B21) |
| [benchmarks/curriculum_scoping.md](benchmarks/curriculum_scoping.md) | Staged curriculum data volumes + time estimates — L0(3min)→L1(45min)→L2(1.5h)→L3(1.7h)→L4(1.7h)→L5(45min) = 6.5h total CPU. 75× reduction vs monolithic. |
| [forekit_investigation.md](forekit_investigation.md) | Legacy forekit/coach/think framework review — block formats, 9-state oral_verb_map, PTSD memory, L1-L2 gating, modern comparison, 3 integration pathways |
| [moe_compatibility.md](moe_compatibility.md) | MoE library analysis — Mixtral/DeepSeekMoE/Qwen2MoE vs custom multi-path ensemble, what to borrow vs build, ADR-005 |

---

## Workflow & Progress

| Document | Description |
|----------|-------------|
| [proglog.md](proglog.md) | Permanent record of completed and removed TODO items — append-only, dated |
| [../TODO.md](../TODO.md) | Front-facing phased task tracker (P0-P6g, C5, X, U, S) |
| [../Train-TODO.md](../Train-TODO.md) | Training-specific run tracker — run IDs, configs, data, time estimates, 6W1H milestones |
| [../README.md#development](../README.md#development) | Developer quick wins with TODO cross-references and file pointers |
| [workflows/colab_cli_workflow.md](workflows/colab_cli_workflow.md) | Colab CLI GPU training — correct patterns per upstream docs, plus what went wrong in the 2026-06-15 session. |
| [workflows/colab_cli_postmortem.md](workflows/colab_cli_postmortem.md) | Post-mortem: 8 failed CLI attempts — root cause was reinventing `colab install`/`colab download` inside exec calls. |
| [plans/plans/serialized-puzzling-bengio.md](plans/plans/serialized-puzzling-bengio.md) | GPU-enabled training plan — scaling ladder, cloud/local designations, Phase 6a-6g |
| [gap_analysis.md](gap_analysis.md) | DeepSeek plans vs current implementation — 16 empty subpackages, 5 missing scripts, 10 unformalized claims |
| [MODULE_LEGEND.md](MODULE_LEGEND.md) | Standardized keys: subpackage namespace map, phase codes, task types, doc designations, axis/compartment short codes |
| [RESOURCE_MAP.md](RESOURCE_MAP.md) | Cross-reference of every resource — source code status, doc designations, data paths, config map, dependency graph |
| [development_pipeline.md](development_pipeline.md) | Full development pipeline: phase gates, verification criteria, milestone map (v0.1→v1.0), dataset progression, optimization forecast |
| [benchmarks/optimization_goals.md](benchmarks/optimization_goals.md) | 9 component-attributed optimization goals with specific metrics, deltas, and citations |
| [activation_trail.md](activation_trail.md) | 6W1H auditable activation trail spec — per-token/episode tracing, data structures, emission points, query patterns, REPL integration |

---

## Reference

These documents are preserved for context and lookup. They are not active specifications.

### 6W1H Theory Documents

| Document | Content |
|----------|---------|
| [6w1hDocuments/6w1h Transformers.txt](6w1hDocuments/6w1h%20Transformers.txt) | 6W1H → Transformer mapping theory |
| [6w1hDocuments/6w1h Represent.txt](6w1hDocuments/6w1h%20Represent.txt) | Interrogative representation framework |
| [6w1hDocuments/6w1h Insight.txt](6w1hDocuments/6w1h%20Insight.txt) | Insight and recursive feedback |
| [6w1hDocuments/6w1h Citations.txt](6w1hDocuments/6w1h%20Citations.txt) | Academic citations and lineage |
| [6w1hDocuments/6w1h Abstractions.txt](6w1hDocuments/6w1h%20Abstractions.txt) | ASTE whitepaper — 4-tier pipeline, dual-pass verification, weight accumulation formula |
| [examples/brain_compartments.md](examples/brain_compartments.md) | Standalone Python tutorial for all 8 compartment classes |

### Document Templates

| Template | Use For |
|----------|---------|
| [templates/SPEC.md](templates/SPEC.md) | New spec documents |
| [templates/PLAN.md](templates/PLAN.md) | New plan documents |
| [templates/PROJECT.md](templates/PROJECT.md) | Project overview documents |
| [templates/ABSTRACT.md](templates/ABSTRACT.md) | Abstract/summary documents |
| [templates/TODO.md](templates/TODO.md) | Task tracking documents |

### Planning

| Document | Description |
|----------|-------------|
| [plans/PLAN.md](plans/PLAN.md) | Original 4-phase plan (define→explore→spec→test) |
| [PROJECT.md](PROJECT.md) | Machine-parseable project metadata (goals, phases, deps) |

---

## Future Specifications (Phase X + 5b/5d/5e)

| Document | Claim | Priority |
|----------|-------|----------|
| [specs/vae_schema_extraction.md](specs/vae_schema_extraction.md) | C7: VAE Schema Extraction during NREM | HIGH |
| [specs/7dim_attention.md](specs/7dim_attention.md) | C10: 7-Dimension Attention Tensor Upgrade | HIGH |
| [specs/bi_hemispheric.md](specs/bi_hemispheric.md) | C5: Bi-Hemispheric Shared Space | MEDIUM |
| [specs/dpm_training.md](specs/dpm_training.md) | C6: DPM Output Head Training Strategy | MEDIUM |
| [specs/compositional_binding.md](specs/compositional_binding.md) | C9: Compositional Binding Triples | MEDIUM |
| [specs/induction_heads.md](specs/induction_heads.md) | C2: Induction Head Circuitry | MEDIUM |
| [specs/runtime_training_loop.md](specs/runtime_training_loop.md) | Runtime→Training live learning loop — motor_bus feedback, XP-driven curriculum, compaction alignment | HIGH |
| [specs/per_compartment_training.md](specs/per_compartment_training.md) | Per-compartment training with trust inheritance — new compartments stabilize via R/Y/G signals from trained ones | HIGH |
| [specs/attentional_skimming.md](specs/attentional_skimming.md) | G/Y/R-gated learning focus — model automatically "skims" known patterns, focuses learning on novel | MEDIUM |
| [specs/post_curriculum_training.md](specs/post_curriculum_training.md) | Post-L3 conversational, creative & generalist training — TinyStories, multi-turn, output grading G1-G7, untagged generalization, cross-compartment pollination | HIGH |
| [legacy_dictgen_system.md](legacy_dictgen_system.md) | Pre-transformer 6W1H dictgen system — Level 1/2 pipeline, think cycle, association graph, MAGI comparison | Reference |

### Planned Implementation (Phases 5b-5e)

| Phase | Status | Key Documents |
|-------|--------|---------------|
| **5b** Compartment Automation | `planned` | `specs/per_compartment_training.md`, `specs/runtime_training_loop.md` |
| **5c** Fixes & Conversion | `in_progress` | C1✅ save/load, C2 Unsloth guard, C3 GGUF test |
| **5d** Generalist Training | `planned` | `specs/post_curriculum_training.md` (TinyStories, CoT, multi-turn) |
| **5e** Inference & Fine-tuning | `planned` | GGUF inference, LoRA experiments, quantized benchmarks, compartment ablation |

---

## Variant Catalog

Every preserved variant is a standalone module in `src/magi/variants/`. Variants share no code with the canonical model — they are independent reference implementations.

| Variant | Module | Lineage | Parameters | Description | Use Case |
|---------|--------|---------|------------|-------------|----------|
| **Dense Taxonomy-Gated** | `magi.variants.taxonomy_gpt` | v003 Alpha-Tax (2025-05) | ~18M (tiny) | Single decoder-only transformer with frozen taxonomy cross-attention and R/Y/G gate injection. No compartment MoE. | Domain-constrained QA, hard taxonomy constraints, ablation baseline vs MoE |
| **Brain-Compartment MoE** | `magi.variants.brain_moe` | src_000 (2025-05) | ~25M (tiny) | Full 8-compartment MoE with SC/FC connectome matrices, developmental gestation, DPM-gated output, G/Y/R coaching. | Biological fidelity, compartment ablation, connectome analysis |
| **Cognitive Signal Bus** | `magi.variants.cognitive_bus` | src_001 (2025-05) | N/A (no ML) | 40 Hz orchestrator with 8 inference-cycle states, EMA doubt/salience tracking, coaching signal emission. No ML components. | System integration testing, coaching signal verification, state transition validation |
| **HUM-GPT Fusion** ⚡ | `magi.model.modeling_hum_gpt` | DeepSeek (2026-05) | ~50M (tiny target) | **Canonical model** — full fusion of compartment MoE + taxonomy cross-attention + episodic memory + consolidation. HF-compatible. | Production training, full architecture experiments |

> ⚡ = Future / under construction

---

## Quick Reference: Where Is...

| Question | Answer |
|----------|--------|
| What are we building? | [abstract.md](abstract.md) |
| Why this design? | [ADR.md](ADR.md) |
| How is the package structured? | [blueprint.md](blueprint.md) |
| How does training progress? | [curriculum.md](curriculum.md) |
| How does the trust engine work? | [6w1h_trust_engine.md](6w1h_trust_engine.md) |
| How does predictive coding work? | [differential_mode.md](differential_mode.md) |
| How does the 40 Hz cycle work? | [cognitive_signal_bus.md](cognitive_signal_bus.md) |
| What did predecessors look like? | [variant_assessment.md](variant_assessment.md) + [legacy_assessment.md](legacy_assessment.md) |
| Where is everything located? | [RESOURCE_MAP.md](RESOURCE_MAP.md) |
| What's the todo list? | [../TODO.md](../TODO.md) |
| What variants can I run? | [Variant Catalog](#variant-catalog) above |
| How do I start developing? | [../README.md#development](../README.md#development) — 10 quick wins |
| How do I train a model? | `scripts/train_base_v3.py` (see [../README.md#quickstart](../README.md#quickstart)) |
| How do I verify a checkpoint? | `scripts/verify_checkpoint.py` |
| What are the key systems? | [../README.md#key-systems-reference](../README.md#key-systems-reference) |
