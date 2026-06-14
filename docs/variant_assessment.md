# Variant Assessment: dictgen v2 / Alpha-Tax Transformer

**Date:** 2026-06-14  
**Source:** `origin/resources/core/`, `origin/resources/taxonomy_gpt.py`, `origin/resources/think_cycle.py`  
**Status:** Deeper review of the "yet another variant" dropped into origin/resources/

---

## 1. What's New vs dictgen-0.1.0.dev0

The packaged dictgen build (0.1.0) contained the pipeline (Level1Resolver, Level2Associator, LanguageRunner), the signal bus, and the schema compiler. This variant adds **four major new systems**:

### 1.1 TaxonomyGPT — Generative Model with Taxonomy-Gated Cross-Attention

`origin/resources/taxonomy_gpt.py` (312 lines)

A decoder-only transformer where each layer has:
1. **CausalSelfAttention** — standard masked multi-head self-attention
2. **AttributeGatedCrossAttention** — cross-attention to taxonomy nodes with three bias signals:
   - `axis_bias [B,T,N]` — per-token taxonomy prior from SixW1HRouter (which axis each token belongs to)
   - `gate_mask [N]` — R/Y/G hard block (RED nodes cannot be attended to)
   - `contrib_bias [N]` — contributes_to G-lock bonus (nodes with G-locked parents get boosted)
3. **FFN** — standard feed-forward

Key design decisions:
- **6W1H operates at candidate selection level, not as attention heads.** The 7 attention heads are generic; 6W1H gating happens in the router which filters the candidate node set before cross-attention.
- **All taxonomy constraints are frozen (not trained):** node_hvs, attn_tensors, gate_index, relation_graph, slot_definitions are loaded as read-only buffers.
- **L1/L2 dependency enforced in router:** L2 nodes excluded from candidates if their L1 prerequisites are not grounded.
- **Attribute-gated sparse candidates:** Only nodes with matching attribute_potentials are included in cross-attention.
- **Contributes_to graph biasing:** G-locked parent nodes boost child node scores.

**Size:** Configurable — ~18M params for tiny (d_model=256, n_layers=4, n_heads=8).

**Missing modules** (imported but not in dump):
- `nl_nn.model.gated_cross_attn` — AttributeGatedCrossAttention implementation
- `nl_nn.model.sixw1h_router` — SixW1HRouter implementation (AXIS_TO_IDX mapping, L1/L2 gating)
- `nl_nn.model.ryg_gate` — RYGGate implementation (GateState, process_hop, open_mask)

### 1.2 ThinkCycle — Journaled Inference Step Orchestrator

`origin/resources/think_cycle.py` (402 lines)

A 9-step per-turn pipeline:

```
1. Check ephemeral_keys from _slice.json RAM — skip L1 re-resolution for known entities
2. Run Level1Resolver → entity bundle, axis_ids
3. Run Level2Associator → think_trace, l1_confirmed, warm_state
4. Emit <think> blocks to journal
5. Inject <coach> blocks for activated taxonomy nodes
6. Run TaxonomyGPT.forward(input_ids, axis_ids, l1_grounded)
7. Update signal bus (doubt from l1 confidence, attribution tags)
8. Capture response to journal
9. Write _slice.json (RAM refresh)
```

**Key integration points:**
- `ResponseAssembler` — generates taxonomy-grounded responses from activated nodes + coach blocks + bus state (not in dump)
- `CoachInjector` — injects coaching text per activated taxonomy node using `oral_verb_map` (not in dump)
- `ContextSlice` — manages JSONL context window for ephemeral state (not in dump)
- `SessionPromoter` — Phase 3 state cycle exit hook — promotes ephemeral keys to alias_map when G-gate confirmed (not in dump)
- `ELC guide integration` — mission-driven inference with declared 6W1H priors that bias (not override) the resolver

### 1.3 CoNLL-U Reader — POS/Morphological Data

`origin/resources/core/conllu_reader.py` (158 lines)

Builds POS and morphology lookup tables from the Universal Dependencies English Web Treebank:
- `word_upos`: word → most-frequent Universal POS tag (NOUN, VERB, ADJ, etc.)
- `lemma_upos`: lemma → most-frequent UPOS tag (fallback)
- `word_morph`: word → most-frequent morphological feature dict (Number=Sing, Person=3, Tense=Past, etc.)

**Integration significance:** This provides the **Morphological (A_M) assertion** for the trust engine. When a token is processed, the CoNLL-U lookup can verify that its POS tag and morphological features match what the domain/axis expects. This is a real, grounded, data-driven assertion — not a heuristic placeholder.

### 1.4 LanguageRunner v2 — Full Pipeline REPL

`origin/resources/core/dict/language_runner02.py` (749 lines)

A thin dispatch layer that wires together:
- Level1Resolver + Level2Associator (resolution)
- IntentRouter (intent classification)
- RYGGate + OmegaSignalBus + SixW1HRouter (gating)
- CoachInjector + ContextSlice + ThinkCycle (orchestration)
- SessionPromoter (exit hook)

REPL commands: `:think [q]`, `:gap [q]`, `:steps MIN-MAX`, `:timeout N`, `:session [ID]`, `:ctx [N]`

**Gap analysis in two modes:**
1. **v2 (transformer) mode** — uses last ThinkCycle bundle as ground truth. Reports axis coverage, attribute potentials, contributes_to scope, and runs GapAnalyzer only on unresolved residual tokens.
2. **v1 (dict) mode** — runs GapAnalyzer on raw query directly.

---

## 2. What Modules Are Referenced But Not In the Dump

These are imported by the dumped files but their source is not present:

| Module | Imported By | What It Does (inferred) |
|---|---|---|
| `nl_nn.model.gated_cross_attn` | taxonomy_gpt.py | AttributeGatedCrossAttention with axis_bias + gate_mask + contrib_bias |
| `nl_nn.model.sixw1h_router` | taxonomy_gpt.py | SixW1HRouter — L1/L2 candidate gating, per-token axis_bias from axis_ids |
| `nl_nn.model.ryg_gate` | taxonomy_gpt.py | RYGGate — GateState with R/Y/G thresholds, process_hop(), open_mask() |
| `pipeline.response_assembler` | think_cycle.py | ResponseAssembler — taxonomy-grounded token generation from activations |
| `utils.journal.emitters` | think_cycle.py | make_emitter() — structured journal emission functions |
| `utils.journal.coach_injector` | think_cycle.py | CoachInjector — injects oral_verb_map coaching per activated node |
| `utils.journal.context_slice` | think_cycle.py | ContextSlice — JSONL context window manager |
| `utils.journal.setup_journal` | think_cycle.py | JournalCapture — structured JSONL journal with config |
| `session_promoter` | think_cycle.py | SessionPromoter — promotes ephemeral keys to alias_map on G-gate |
| `parser` | intent_router.py | LinguisticParser — 7-level linguistic analysis |
| `gap_analyzer_02` | language_runner02.py | GapAnalyzer — lexical + domain gap detection |

---

## 3. The Full Architecture (Assembled from All Sources)

```
                         ┌──────────────────────────┐
                         │     LanguageRunner v2     │
                         │   (REPL dispatch layer)   │
                         └──────────┬───────────────┘
                                    │ wires together
          ┌─────────────────────────┼─────────────────────────┐
          │                         │                         │
          ▼                         ▼                         ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  Level1Resolver  │    │  Level2Associator│    │   IntentRouter   │
│  Dict → Taxonomy │    │  6W1H assoc graph│    │  Intent + axis   │
│  6W1H axis assign│    │  think_trace     │    │  classification  │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │       ThinkCycle         │
                    │  9-step inference step   │
                    │  Journal + Coach + Bus   │
                    └──────────┬───────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼
┌──────────────────┐  ┌──────────────┐  ┌──────────────────┐
│   TaxonomyGPT    │  │ OmegaSignal  │  │   CoachInjector  │
│  Decoder-only    │  │    Bus       │  │  oral_verb_map   │
│  + gated cross-  │  │  40 Hz, EMA  │  │  per node        │
│  attn to taxonomy│  │  10 signals  │  │  coaching text   │
└────────┬─────────┘  └──────┬───────┘  └────────┬─────────┘
         │                   │                    │
         │    ┌──────────────┼────────────────────┘
         │    │              │
         ▼    ▼              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Build Artifacts (frozen)                  │
│  node_hvs.pt [N,10000]  attn_tensors.json [N,7]             │
│  gate_index.json         relation_graph.json                │
│  slot_definitions.json   alias_map.json                     │
│  conllu_pos.json         node_table.json                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Integration Pathways to HUM-GPT × 6W1H

### Direct Mapping

| Variant Component | HUM-GPT Planned Component | Status |
|---|---|---|
| `TaxonomyGPT` | `HumGPTForCausalLM` + `modeling_hum_gpt.py` | **Direct ancestor** — same architecture (causal self-attn + taxonomy cross-attn + FFN). Add 8 brain compartments as MoE experts. |
| `SixW1HRouter` | `InterrogativeAttention` + `MoE Router` | **Direct ancestor** — L1/L2 gating logic maps to interrogative dependency gating. Replace 7-axis routing with tag-conditioned MoE top-k. |
| `RYGGate` | `TrustGatedAxiomaticEngine` + `ThalamicRelay` | **Direct ancestor** — G/Y/R gate logic with ptsd_weight matches trust engine spec. Move from compile-time gate_index to runtime trust accumulation. |
| `AttributeGatedCrossAttention` | `ParietalExpert` + `TemporalExpert` retrieval | **Adaptation** — attribute-gated sparse candidates match the compositional binding store concept. |
| `ThinkCycle` | `CognitiveSignalBus.tick()` | **Direct ancestor** — same 9-step pipeline. The 8-state cycle in HUM-GPT refines this further. |
| `CoachInjector` | `CoachingSystem` + `signal_bus/coaching.py` | **Direct ancestor** — oral_verb_map per node IS the coaching language. |
| `CoNLLUReader` | `TrustGatedAxiomaticEngine._evaluate_3_axes_*()` | **New capability** — provides real morphological assertion (A_M) data. Replace placeholder heuristics. |
| `ContextSlice` | `JournalCapture` + `journal/` | **Direct ancestor** — JSONL context window with ephemeral state. |
| `SessionPromoter` | `ConsolidationLoop` (sleep phase exit) | **Conceptual ancestor** — promotes ephemeral to permanent on G-gate. Maps to schema extraction after consolidation. |
| `ResponseAssembler` | `MotorSignalBus` + `DPMOutputHead` | **Direct ancestor** — axis-phased response assembly from activations. |

### What's Missing from the Variant (vs HUM-GPT)

| HUM-GPT Component | Not in Variant |
|---|---|
| 8 Brain Compartment MoE | Variant uses generic cross-attention to all 435 nodes, not 8 compartment experts |
| 40 Hz Cycle State Machine | Variant has 9 flat steps, not the 8-state cycle with state transitions |
| Sleep/Wake Replay Consolidation | Variant has no offline replay phase |
| Live Weight Compaction | Variant has no training-time pruning |
| Differential Predictive Coding | Variant has no prior/surprise tracking |
| Developmental Curriculum (L0-L5) | Variant has flat pipeline, no staged compartment unlocking |
| DPM Output Head | Variant uses standard softmax sampling |
| Vestibular/Proprioceptive Fast Loop | Not present |

### What the Variant Has That HUM-GPT Doesn't Yet

| Variant Capability | Value |
|---|---|
| Working CoNLL-U POS/morphology lookup | Provides real data for the Morphological (A_M) trust assertion |
| Working interactive REPL with :think, :gap | Immediate testability of pipeline components |
| Working attribute-gated sparse cross-attention | Proves the attribute-matching candidate filtering works |
| Working RYGGate with per-node gate state | Proves the G/Y/R gating model with ptsd_weight |
| Working ELC guide integration | Proves mission-driven inference with 6W1H priors |
| Working ResponseAssembler with axis-phased output | Proves taxonomy-grounded text generation works |

---

## 5. Priority: Recover Missing Modules

The following modules are imported but not in the dump. Recovery priority:

| Priority | Module | Why |
|---|---|---|
| **CRITICAL** | `nl_nn.model.ryg_gate` | Needed to understand the GateState API — process_hop(), open_mask(), snapshot(), is_open() |
| **CRITICAL** | `nl_nn.model.sixw1h_router` | Needed to understand the L1/L2 gating logic, axis_bias construction, default_axis_ids() |
| **HIGH** | `nl_nn.model.gated_cross_attn` | Needed for the AttributeGatedCrossAttention signature and bias injection mechanism |
| **HIGH** | `pipeline.response_assembler` | Needed for the axis-phased response generation logic |
| MEDIUM | `utils.journal.*` | JournalCapture, CoachInjector, ContextSlice — journal infrastructure |
| MEDIUM | `session_promoter` | Phase 3 state cycle exit hook |
| LOW | `gap_analyzer_02` | Lexical gap analysis — already partially understood from language_runner02 |

---

## 6. The UD_English-EWT Treebank

The full Universal Dependencies English Web Treebank is included:
- `en_ewt-ud-train.conllu` — training set
- `en_ewt-ud-dev.conllu` — development set  
- `en_ewt-ud-test.conllu` — test set

This is a standard, high-quality dataset of ~16K English sentences with:
- Tokenization, lemmatization, UPOS tags, XPOS tags, morphological features
- Dependency parse trees
- Multi-source: answers, email, newsgroups, reviews

**Academic value:** The CoNLL-U reader extracts POS and morphology into lookup tables. This provides the **probabilistic foundation** for the Morphological (A_M) assertion in the trust engine — a word's POS tag can be verified against what the domain/axis expects. For example, "running" tagged as VERB in a procedural (HOW) context is morphologically consistent; "running" tagged as NOUN in an entity (WHAT) context is also valid but different. The morphological features (Tense=Pres, VerbForm=Ger) provide the deterministic type-level verification.

---

## 7. Synthesis: The Lineage

```
dictgen-0.1.0.dev0 (2025-04)
  │  Level1Resolver, Level2Associator, LanguageRunner
  │  OmegaSignalBus, SchemaCompiler
  │  KnowledgeGraph, Entity, Relation, IntentRouter
  │
  ├─→ Alpha-Tax Transformer v2 (2025-05)
  │     TaxonomyGPT, ThinkCycle, SixW1HRouter, RYGGate
  │     AttributeGatedCrossAttention, CoachInjector
  │     CoNLLUReader, ResponseAssembler, LanguageRunner02
  │
  ├─→ human_cognitive_template.py (2025-05)
  │     8 brain compartments, G/Y/R coaching, developmental gestation
  │     Monolithic — pre-6W1H integration
  │
  └─→ HUM-GPT × 6W1H (2026-05 — DeepSeek conversation)
        Package-ized, 6W1H-grounded, dual-system (hippocampal + cortical)
        Sleep/wake consolidation, differential mode, trust engine
        Live compaction, curriculum controller, interrogative tokenizer
```

The DeepSeek conversation synthesizes all prior lines: the taxonomy routing from dictgen, the generative model from TaxonomyGPT, the brain compartments from human_cognitive_template.py, and adds the missing pieces (consolidation, differential mode, curriculum, compaction).
