# Gap Analysis — DeepSeek Plans vs Current Implementation

**Date:** 2026-06-14
**Audit scope:** All 3 DeepSeek export files, 15+ spec docs, 22-subpackage structure, 3 preserved variants, HF model skeleton

---

## Summary

| Category | Count |
|----------|-------|
| Spec documents created from DeepSeek exports | 15 |
| Additional assessment/synthesis docs | 5 |
| Variant modules preserved with substantive code | 3 (2,583 lines) |
| Prototype engines placed | 2 (269 lines) |
| HF model skeleton | 1 (611 lines, placeholder MoE + cross-attn) |
| **Empty subpackages (0-byte `__init__.py` only)** | **16 of 22** |
| **Planned scripts NOT implemented** | **5** |
| **Architectural claims not formalized** | **10** |
| Phase 0 TODO items complete | 11 of 11 |
| Phase 0.5 TODO items complete | 10 of 15 |

---

## A. What's Done (Check Off)

### Specs from DeepSeek Exports (all complete)
- [x] `docs/ADR.md` — 4 architecture decisions
- [x] `docs/abstract.md` — Academic abstract with data flow
- [x] `docs/blueprint.md` — 22 subpackages, component catalog, dependency map
- [x] `docs/curriculum.md` — L0-L5 developmental staging
- [x] `docs/6w1h_trust_engine.md` — Dual-pass D/P/M assertions, weight formula
- [x] `docs/differential_mode.md` — PriorStore, SurpriseTracker, TrustUpdater
- [x] `docs/cognitive_signal_bus.md` — 40 Hz cycle, 8-state diagram

### Package & Code
- [x] `src/magi/config/__init__.py` — Canonical path resolution
- [x] `src/magi/config/configuration.py` — HumGPTConfig (HF PretrainedConfig)
- [x] `src/magi/types.py` — 9 enums, L1/L2 maps, curriculum tables
- [x] `src/magi/__init__.py` — Public API, __version__
- [x] `src/magi/engine/state_engine.py` — DeterministicStateEngine (prototype)
- [x] `src/magi/trust/engine.py` — TrustGatedAxiomaticEngine (prototype)
- [x] `src/magi/trust/assertions.py` — AssertionResult + TrustSignature
- [x] `src/magi/model/modeling_hum_gpt.py` — HF model skeleton (611 lines)
- [x] `src/magi/variants/` — 3 preserved variants with registry (2,583 lines)

### Assessment & Infrastructure
- [x] `docs/legacy_assessment.md`, `docs/variant_assessment.md`, `docs/repo_synthesis.md`
- [x] `docs/taxonomy_mapping.md`, `docs/diffs/variant_comparison.md`
- [x] `docs/benchmarks/benchmark_spec.md` — 21 benchmarks
- [x] `docs/forekit_investigation.md` — Forekit framework review
- [x] `docs/PROJECT.md` — Complete project metadata with goals and milestones
- [x] `docs/proglog.md` — Permanent progress log
- [x] `docs/index.md` — Sectioned documentation index
- [x] `data/taxonomy/uni_router.json` + `uni_router_state.json`
- [x] `pip install -e .` — Editable install

---

## B. What's NOT Implemented (Missing from DeepSeek Plans)

### B1. Critical Architecture — Empty Subpackages

| Subpackage | Spec Doc? | DeepSeek Origin | Priority |
|------------|-----------|-----------------|----------|
| `model/compartments/` (10 files) | `examples/brain_compartments.md` (tutorial, not spec) | DeepSeek File 2 — 8 brain regions as MoE experts | **CRITICAL** |
| `model/moe/` (3 files) | No dedicated spec; `blueprint.md` component-level | DeepSeek File 2 — tag-conditioned + learned top-k gating | **CRITICAL** |
| `model/attention/` (3 files) | Distributed across `6w1h_trust_engine.md`, `cognitive_signal_bus.md` | DeepSeek Files 1+2 — Q/K/V by 6W1H decomposition | **HIGH** |
| `model/output/` (2 files) | Distributed across multiple docs | DeepSeek File 2 — DPM sampling | **HIGH** |
| `gating/` (5 files) | `6w1h_trust_engine.md`, `forekit_investigation.md` — well-documented but dispersed | v003 experiments — RYGGate, SixW1HRouter, L1L2Gating, GateLogic, GatedCrossAttn | **CRITICAL** |
| `signal_bus/` (3 files) | `cognitive_signal_bus.md` | DeepSeek File 2 — 40 Hz orchestrator | **HIGH** |
| `curriculum/` (4 files) | `curriculum.md` | DeepSeek File 2 — InterrogativeStack, Controller, Metrics | **MEDIUM** |
| `differential/` (3 files) | `differential_mode.md` | DeepSeek File 2 — PriorStore, SurpriseTracker, TrustUpdater | **MEDIUM** |
| `memory/` (5 files) | Distributed across `curriculum.md`, `differential_mode.md`, `abstract.md` | DeepSeek File 2 — EpisodicStore, ReplayBuffer, Consolidation | **MEDIUM** |
| `trust/` | `6w1h_trust_engine.md` — has prototypes but needs gating integration | DeepSeek File 2 — full G/Y/R infrastructure | **HIGH** |
| `tokenization/` (4 files) | Listed in `blueprint.md` — no dedicated spec | DeepSeek File 2 — InterrogativeTokenizer, WH lexicon, tag vocab | **MEDIUM** |
| `training/` (2 files) | No dedicated spec | DeepSeek File 2 — LiveCompactor | **LOW** |
| `journal/` (2 files) | `cognitive_signal_bus.md`, `forekit_investigation.md` | v003 — JournalCapture, CoachInjector | **LOW** |
| `grounding/` (2 files) | `differential_mode.md` (tangential) | DeepSeek File 2 — anatomical invariants | **LOW** |
| `data/` (1 file) | No dedicated spec | DeepSeek File 2 — CurriculumDataset | **LOW** |
| `scripts/` (5 files) | `blueprint.md` lists them | DeepSeek File 2 — 5 scripts named | **MEDIUM** |
| `utils/` (3 files) | No dedicated spec | Boilerplate utilities | **LOW** |

### B2. Missing Scripts (Named in DeepSeek Exports)

| Script | Status | Lines in Export |
|--------|--------|-----------------|
| `train_with_curriculum.py` | **Extracted today** → `src/magi/scripts/train_with_curriculum.py` | ~700-line draft in File 2 |
| `eval_interrogative.py` | **NOT IMPLEMENTED** | Named but not drafted |
| `replay_demo.py` | **NOT IMPLEMENTED** | Named but not drafted |
| `interrogative_loop.py` | **NOT IMPLEMENTED** | Referenced in File 1 as "tiny prototype" |
| `train_hum_gpt.py` | **NOT IMPLEMENTED** | Named in blueprint |

### B3. Candidate Subpackage Mergers

| Directory | Merge Into | Rationale |
|-----------|-----------|-----------|
| `data/` → `training/` or `curriculum/` | Sole purpose (`CurriculumDataset`) is part of training pipeline |
| `journal/` → `signal_bus/` | Journal serves the signal bus and coaching system |
| `grounding/` → `config/` or `differential/` | Grounding loads config invariants |

---

## C. 10 Architectural Claims Not Yet Formalized

These are claims from the DeepSeek conversation that have no dedicated spec document:

| # | Claim | Current Status | Priority |
|---|-------|---------------|----------|
| C1 | **Exponential Acceleration Justification** — "biological 25 years → hours/days of compute" scaling analysis | Stated as intuition in ADR, abstract, curriculum — no formal analysis | **LOW** |
| C2 | **Induction Head Circuitry** — how recursive feedback (X_new = X_old + §) produces cognitive emergence | Stated in `6w1h_trust_engine.md` — no mechanistic spec | **MEDIUM** |
| C3 | **Live Weight Compaction Algorithm** — importance-based pruning with safety rollback | 500-line Python draft in DeepSeek File 2 extracted today → `train_with_curriculum.py` | **DONE** |
| C4 | **Fast Vestibular/Proprioceptive Loop** — 200 Hz cerebellar correction, 5× the main cycle rate | Described in `cognitive_signal_bus.md` — no formal interaction spec | **LOW** |
| C5 | **Bi-Hemispheric Shared Space** — probabilistic + deterministic model pair, SHA-pattern fast path | Noted in `PROJECT.md` OC2 — never formalized | **MEDIUM** |
| C6 | **DPM Output Head Training Strategy** — mode classifier, mode balancing, per-mode loss functions | Described in multiple docs — no training strategy doc | **MEDIUM** |
| C7 | **Schema Extraction via VAE During NREM** — VAE architecture, reconstruction objective, schema representation | Mentioned in `abstract.md`, `curriculum.md` — no formal spec | **HIGH** |
| C8 | **Cross-Domain Convergence Detection** — shared attribute keys as structural encoding of meaning equivalence | Key design insight from `legacy_assessment.md` — never formalized | **LOW** |
| C9 | **Compositional Binding Triples** — `(subject, relation, object)` with distance-aware similarity | Stated in `abstract.md` — no data structure or algorithm spec | **MEDIUM** |
| C10 | **7-Dimension Attention Tensor Upgrade** — 4-dim → 7-dim mapping, axis projections, head interaction | Known gap from `legacy_assessment.md` — never formalized | **HIGH** |

---

## D. Phase Mapping: Spec Docs → Implementation

| Phase | Spec Doc(s) | Subpackage to Fill | Status |
|-------|------------|-------------------|--------|
| Phase 1 | `6w1h_trust_engine.md`, `forekit_investigation.md` | `gating/` (5 files) | **NEXT** |
| Phase 2 | `cognitive_signal_bus.md` | `signal_bus/` (3 files) | Pending |
| Phase 3 | `blueprint.md`, `examples/brain_compartments.md` | `model/compartments/`, `model/moe/`, `model/attention/`, `model/output/` | Pending |
| Phase 4 | `curriculum.md`, `differential_mode.md`, `abstract.md` | `memory/`, `differential/` | Pending |
| Phase 5 | `curriculum.md`, extracted `train_with_curriculum.py` | `curriculum/`, `training/`, `scripts/` | Pending |
| Phase X | C1-C10 (10 claims above) | New spec docs in `docs/specs/` | **PLANNED** |

---

## E. What the DeepSeek Export Files Contain

| File | Key Content |
|------|------------|
| `DeepSeek.md` (main) | Full architecture discussion, 6W1H → Transformer mapping, package tree, TODO list, `interrogative_loop.py` reference |
| `DeepSeek(1).md` | **`train_with_curriculum.py` full draft** (~700 lines: CurriculumDataset, LiveCompactor, CurriculumTrainer, sleep phase, differential mode, level advancement). Also: MoE routing discussion, curriculum staging, Unsloth/HF integration |
| `DeepSeek(2).md` | Trust engine deep dive, 40 Hz cycle, DPM output, REPL interface, coaching signals |

### Scripts Extracted Today

- `src/magi/scripts/train_with_curriculum.py` — Cleaned from DeepSeek(1).md, lines 365-860. Contains: `CurriculumDataset`, `CurriculumTrainingArguments`, `LiveCompactor`, `CurriculumTrainer`. Marked with `# [DEEPSEEK EXPORT — needs adaptation]` header.
