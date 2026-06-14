# Legacy Asset Assessment & Integration Pathways

**Date:** 2026-06-14  
**Scope:** Origin resources kit, legacy config system, dictgen-0.1.0.dev0 build  
**Purpose:** Assess relevance to planned HUM-GPT × 6W1H architecture; define integration pathways

---

## 1. Origin Resources Kit → `src/magi/config/regex/`

### What Was Found

19 JSON files plus one markdown document, described as a "small JSON kit" normally used by classifiers under a `regex/` directory. Each file cataloged below with assessed utility:

### 6W1H Domain Files

| File | Size | Content | Maps To | Priority |
|---|---|---|---|---|
| `6w1h_index.json` | 10KB | Hexagonal 6W1H model: edges as enumeration parameters, step-length dimensional expansion (0D→nD), cross-domain inheritance | `src/magi/tokenization/wh_lexicon.py` — canonical 6W1H structure beyond flat 7-axis | **HIGH** |
| `6w1h_estn.json` | 16KB | Ephemeral/Semantic/Temporal/Narrative subdomain with step-length controlled expansion; recursion examples | `src/magi/curriculum/interrogative_stack.py` — depth-controlled recursion | **HIGH** |
| `6w1h_adjective.json` | 8KB | Adjective domain enumeration by 6W1H dimensions with step-length examples | `src/magi/tokenization/tag_vocab.py` — domain-specific WH tagging | MEDIUM |
| `6w1h_recursion.json` | 5KB | Recursive 6W1H patterns | `src/magi/engine/state_engine.py` — recursive depth examples | MEDIUM |
| `grammatical_6w1h.json` | 10KB | Grammatical domain 6W1H with paradigm enumeration | `src/magi/tokenization/` — grammar-aware token tagging | LOW |

### Taxonomy & Routing Files

| File | Size | Content | Maps To | Priority |
|---|---|---|---|---|
| `uni_router.json` | 309KB | **The master taxonomy** — 37 top-level keys, 435 nodes, 10 compartments, signal bus, tool axioms, attn hooks, linguistic layers, 6W1H dependency graph | **The canonical source** for `schema_compiler.py` input; already represented in legacy `uni_router_taxonomy.json` | **CRITICAL** |
| `universal_linguistic_taxonomy.json` | 2KB | Stub — older/smaller taxonomy variant | Reference only; superseded by uni_router | LOW |
| `langmatrix_index.json` | 25KB | Language matrix index — cross-linguistic patterns | Future multilingual tokenization | LOW |
| `ling_hier.json` | 4KB | Linguistic hierarchy tree | `src/magi/tokenization/` — hierarchy reference | LOW |
| `english_hier.json` | 1KB | English-specific 7-level hierarchy (L1 phonology → L7 discourse) | Already embedded in `uni_router_taxonomy.json → english_hierarchy` | DONE |
| `english_composition.json` | 39KB | English composition patterns — comprehensive | `src/magi/tokenization/` — grammar pattern rules | MEDIUM |

### Coaching & Signal Files

| File | Size | Content | Maps To | Priority |
|---|---|---|---|---|
| `GYR_Coaching_Signal_v1.0.json` | 4KB | **Complete G/Y/R coaching spec**: signal format, grade definitions (reinforce/fix/gap), attribution examples, blame propagation rules (depth=2, decay=0.7), coaching signal routing | `src/magi/signal_bus/coaching.py` — the canonical coaching signal format | **CRITICAL** |
| `connect_to_me.json` | 4KB | Connectome mapping between compartments | `src/magi/model/compartments/frontal.py` — connectome initialization | MEDIUM |

### System & Academic Files

| File | Size | Content | Maps To | Priority |
|---|---|---|---|---|
| `academia.json` | 1KB | Academic domain hooks — "synergetic hooks" with prewritten conversational prompts | `src/magi/curriculum/` — curriculum coaching language | LOW |
| `mag_tree.json` | 23KB | MAG taxonomy tree — entity composition hierarchy | `src/magi/grounding/anatomical.py` — MAG embedding paths | MEDIUM |
| `unas_projection.json` | 9KB | UNAS projection schema | Reference; architectural pattern | LOW |
| `grammar_tseries.json` | 19KB | Grammar time series patterns | `src/magi/tokenization/` — temporal grammar patterns | LOW |
| `example_master_regex.json` | 10KB | **Duplicate of `linguistic_layers`** from uni_router — 17 sections covering L1 graphology through L7 discourse + domain patterns | **DO NOT USE** — load from taxonomy's `linguistic_layers` key instead; this is a stale copy | DEPRECATED |
| `en-Hexagon.md` | 9KB | English hexagon model markdown — narrative description of the 6W1H hexagonal enumeration framework | Reference documentation | LOW |

### Recommended Actions

1. **CRITICAL — `GYR_Coaching_Signal_v1.0.json`**: Use as the canonical schema for `src/magi/signal_bus/coaching.py`. The signal format, grade actions, and blame propagation rules are exact matches for the HUM-GPT coaching system.
2. **CRITICAL — `uni_router.json`**: Understand that this IS `uni_router_taxonomy.json` (the 309KB copy in `resources/` is a snapshot). The canonical version lives in the legacy config. The schema compiler already processes it.
3. **HIGH — `6w1h_index.json` + `6w1h_estn.json`**: These encode the **hexagonal** 6W1H model (not 7 flat axes) with dimensional expansion controlled by enumeration step length. This is a more nuanced model than the flat 7-axis used in the current prototypes. The step-length → dimensionality mapping (short=0D→1D, medium=1D→2D, long=2D→nD) provides a mathematical basis for the recursive deepening described in the curriculum spec.
4. **DEPRECATED — `example_master_regex.json`**: Flag as stale. The canonical source is `uni_router_taxonomy.json → linguistic_layers`. Any module loading this should be rerouted.

---

## 2. Legacy Config System Assessment

### `uni_router_taxonomy.json` (308KB, 37 top-level keys, 435 nodes)

**Status:** The canonical taxonomy artifact. Version 3.1-taxonomy.

**What it actually is** (beyond "a taxonomy"):
1. **Knowledge tree** — 435 nodes across 9 domain buckets with recursive `inherits_from`/`contributes_to` structure
2. **Runtime gating policy** — Every node carries `gate_default`, `gap_threshold`, `morph_defaults.gate_logic` (G/Y/R formulas including `ptsd_weight`)
3. **Cognition compartment model** — 10 compartments with anatomical primaries, topological metaphors, evolutionary `worm_lineage` from 600 mya
4. **Signal bus specification** — 10 signal types, 40 Hz clock, inter-compartment routing table, 8 inference-cycle states
5. **Tool registry** — 23 canonical tools including pixel pipeline (016-021)
6. **Linguistic hierarchy** — 7 levels L1-L7, 17 linguistic layer keys, bash 6W1H command index
7. **Agent/runtime metadata** — `morph_os_attn_hooks` (transformer attention injection points HR-01 to HR-07), `morph_os_native_functions` (colony bootstrap), `morph_os_rgy_ptsd` (trust grading, PTSD arrays)

**Critical architectural findings** (from the 9-pass read log):

1. **6W1H is a 2-level dependency hierarchy, NOT 7 flat equal channels:**
   - L1 (no deps): WHAT, WHERE, WHEN — can be asked of anything
   - L2 (require L1): WHY→(WHAT,WHERE), WHO→(WHERE), HOW→(WHAT,WHEN), WHICH→(WHAT,WHERE)
   - L2 scores must be **gated by L1 confidence** — not equal-weighted

2. **The taxonomy defines a "grounding floor"** — 2063 unique attribute_potential keys, with physical/anatomical constant nodes (Classical Mechanics, EM, Acoustics, Optics) providing the measurable foundation. 6W1H recursion bottoms out at nodes with real units (hertz, decibels, meters, joules).

3. **Cross-domain convergence via shared attribute keys:**
   - Phoneme Primitives (04.04.01.01) and Acoustics (01.00.11) share 4 identical attribute keys at matching values → cosine similarity = 1.0
   - This IS the structural encoding of cross-domain meaning equivalence

4. **Attn_tensor issue:** Raw taxonomy shows uniform `[0.143×7]` defaults. The compiled `attn_tensors.json` (from `schema_compiler.py`) has 362 unique non-uniform patterns derived from `attribute_potentials`. Always use the compiled artifact.

5. **7 hook points (HR-01 to HR-07)** are entry seeds into the recursive 6W1H hierarchy — each is an anchored entry point into a domain family. 7 hooks × recursive 6W1H depth = full coverage.

6. **Known gaps:**
   - `formal_sciences.logic` (05.04) is structurally incomplete (missing brain_compartment, gate_logic, oral_verb_map)
   - `parsed_embeddings.tokens` is stale (from v2 schema text)
   - `pixel_cluster[4]` in tool 016 is undefined
   - No phoneme/audio tools exist (022-025 planned but absent)
   - Naming drift between `arts_and_humanities.philosophy` and hook path `06_PHILOSOPHY_AND_ETHICS`
   - `lint_config._populated: false` — stub

### `uni_router_state.json` (1.1MB)

**Status:** Runtime traversal state for all 435 taxonomy nodes. Schema version 3.0-design-b-state.

**Structure:** `{schema_version, taxonomy_hash, taxonomy_version, split_date, last_session_id, last_updated, total_nodes_with_state, nodes}`

**Purpose:** `Level2Associator` was designed to load this file for warm-starting association graphs. It is generated from the taxonomy — not hand-authored. Its stale `gpt_tax/` path simply needs updating to point to the new config location.

### Assessment Against Planned Direction

The legacy config system is **directly compatible** with the planned HUM-GPT × 6W1H architecture. Specifically:

| Planned Component | Legacy Equivalent | Compatibility |
|---|---|---|
| `HumGPTConfig` | `uni_router_taxonomy.json → schema` | ✅ Same layer contract (L0+L1 taxonomy) |
| `CompartmentSpec` | `compartment_atlas` + `worm_lineage` | ✅ Same 10 compartments with anatomical primaries |
| `CurriculumConfig` | `morph_defaults.gate_logic` per node | ✅ Same G/Y/R thresholds with ptsd_weight |
| `InterrogativeTokenizer` | `linguistic_layers` (17 keys) | ✅ L1-L7 hierarchy already defined |
| `WH_LEXICON` | `bash_6w1h_index` → per-command 6W1H metadata | ✅ Pattern established; extend to token space |
| `TrustGatedAxiomaticEngine` | `morph_defaults.gate_logic` + `morph_os_rgy_ptsd` | ✅ Same G/Y/R formula structure |
| `CognitiveSignalBus` | `omega_signal_bus` section | ✅ Same 10 signal types, 40 Hz, 8 states |
| `FrontalRouter` | `morph_os_attn_hooks` (HR-01 to HR-07) | ✅ Hook points designed for attention injection |
| `ConsolidationLoop` | `omega_2` compartment (Logger/Hippocampus) | ✅ Role defined; implementation deferred |
| Coaching signals | `GYR_Coaching_Signal_v1.0.json` | ✅ Exact match |
| Grounding/anatomical | `anatomical_to_omega_map` (15 entries) | ✅ Brain→compartment wiring defined |

**Key divergence:** The legacy system uses a 4-dim attn_tensor in some places (pre-6W1H expansion). The new system uses 7-dim. The `morph_os_attn_hooks` attention tensors still use old 4-dim format [WHAT,WHERE,WHEN,WHY]. These need upgrading to 7-dim [WHAT,WHERE,WHEN,WHY,WHO,HOW,WHICH].

### Recommended Actions

1. **Use `uni_router_taxonomy.json` as the canonical input** to `schema_compiler.py`. Do not fork it.
2. **Upgrade `morph_os_attn_hooks`** from 4-dim to 7-dim attn tensors to match the current axis space.
3. **Fix `formal_sciences.logic` (05.04)** — the only known structurally incomplete node.
4. **Define `pixel_cluster[4]`** in tool 016 spec — three candidate interpretations exist (spatial, photometric, radiometric).
5. **Formalize the 5 implicit ADRs** from the read log into `docs/adr/ADR-00x.md` files.
6. **Wire existing tools** (omega_signal_bus.py, reaction_engine.py, self_teach.py, taxonomy_driver.py) rather than rebuilding them.

---

## 3. Legacy Build: `dictgen-0.1.0.dev0`

### Package Inventory

```
dictgen/
├── pipeline/
│   ├── level1_resolver.py      (449 lines) ✅ WORKING
│   ├── level2_associator.py    (associates entities into graphs)
│   └── language_runner.py      (main CLI entry point)
├── core/
│   ├── omega_signal_bus.py     (197 lines) ✅ WORKING — full 40 Hz bus
│   ├── schema_compiler.py      (519 lines) ✅ WORKING — taxonomy→build artifacts
│   ├── knowledge_graph.py      (graph construction)
│   ├── entity.py               (entity model)
│   ├── relation.py             (relation model)
│   └── intent_router.py        (intent classification + routing)
├── config/
│   └── _paths.py               (filesystem path resolution)
└── lib/
    ├── nltk/                    (vendored NLTK subset — 25 files)
    └── spacy/                   (vendored spaCy subset — partial)
```

### Key Working Components

#### `level1_resolver.py` — Dictionary-Backed Entity Resolver

**What it does:**
1. Loads a Webster's dictionary (~100K entries) and the uni_router taxonomy
2. Tokenizes a query, strips stopwords
3. Looks up each token (with morphological fallbacks: plural strip, -ing/-ed/-er strip)
4. Maps each found word to taxonomy nodes via token-index overlap scoring
5. Assigns each entity a 6W1H axis (WHAT/WHERE/WHEN/WHY/WHO/HOW/WHICH) via signal word heuristics
6. Builds a routing pathway ordered by 6W1H dependency (L1 before L2)
7. Assembles a structured Level 1 response with definitions in axis order

**Key design decisions:**
- Uses the 6W1H dependency graph from the taxonomy (`6w1h_dependency_graph`)
- Orders entities: L1 (WHAT, WHERE, WHEN) before L2 (WHY, WHO, HOW, WHICH)
- Within same axis, orders by match score
- Uses IDF-style cutoffs to filter generic terms from taxonomy matching

**Academic relevance:** This is a working implementation of the "init" layer described in the HUM-GPT abstract — the system that gives baseline coherence from a dictionary before any learned routing. The 6W1H dependency-gated routing pathway is exactly what the curriculum spec calls for at Level 0 (Sensorimotor/What).

#### `omega_signal_bus.py` — 40 Hz Signal Bus

**What it implements:**
- 10 signal types: DOUBT_COEFFICIENT, SALIENCE_GATE, CONFLICT_FLAG, ATTRIBUTION_TAG, CANDIDATE_SIGNAL, FEEDBACK_SIGNAL, PATTERN_SIGNAL, PIXEL_VECTOR (stub), PHONEME_VECTOR (stub), MOTOR_COMMAND (stub)
- 8 inference cycle states: IDLE → PERCEIVE → QUERY → CANDIDATE_GEN → GATE → SETTLE → EMIT → SELF_REFERENCE
- EMA tracking (α=0.15) for doubt, salience, conflict
- Attribution convergence detection (cross-domain tag events)
- Ring-buffer event log (256 events)
- `snapshot()`, `recent_log()`, `recent_attributions()`, `reset()`

**Status:** Working. `doubt_coefficient`, `salience_gate`, `conflict_flag`, `attribution_tag` are fully implemented. `pixel_vector`, `phoneme_vector`, `motor_command` are stubs.

**Integration path:** This IS the bus implementation for `src/magi/signal_bus/cognitive_signal_bus.py`. The new spec adds coaching signal emission and developmental staging — these extend the existing bus, not replace it.

#### `schema_compiler.py` — Taxonomy → Build Artifacts

**What it compiles:**
1. `node_table.json` — 435 flat node records with runtime path/oral helpers
2. `attn_tensors.json` — `{node_id: [7 floats]}` derived from `attribute_potentials` (NOT the uniform defaults)
3. `gate_index.json` — `{node_id: {gate_default, gap_threshold, brain_compartment, flag, path}}`
4. `relation_graph.json` — `{node_id: {contributes_to, inherits_from}}` with resolved references
5. `slot_definitions.json` — `{node_id: {attribute_potentials}}`
6. `alias_map.json` — 1406 entries: word/phrase → node_id (from names, paths, attributes, oral helpers)
7. `node_hvs.pt` — 435 prefix-compositional HD vectors at D=10000

**Key algorithm — attn_tensor derivation:**
The compiler derives per-node 7-dim attention weights from `attribute_potentials` by matching attribute key names against 7 axis-specific signal word sets (e.g., "measurement", "definition", "identity" → WHAT axis; "location", "region", "spatial" → WHERE axis). It then blends with `morph_defaults.attn_tensor_default` and normalizes. This produces the **real non-uniform weights** (362 unique patterns) that the raw taxonomy's uniform defaults don't show.

**Key algorithm — node_hvs.pt generation:**
Prefix-compositional HD vectors: each node_id is split by `.`, each component is hashed to a random bipolar vector at D=10000, components are summed, and the result is binarized to {-1, +1}. This ensures hierarchical proximity — `04.04.02` (Morphology) is geometrically close to `04.04` (Linguistics) because they share the prefix hash components.

**Integration path:** This IS the compiler. It already produces all the artifacts the new architecture needs. The new `HumGPTConfig` should load from these compiled artifacts.

### Academic Relevance

The `dictgen` build demonstrates several claims made in the HUM-GPT abstract:

1. **Dictionary-backed coherence before learned routing:** `Level1Resolver` provides a baseline coherent response from dictionary definitions + taxonomy routing before any model training. This is the "cold start" solution to the "initial primitive binding requires curated data" open challenge.

2. **6W1H dependency-gated routing:** The resolver orders entities by the 6W1H dependency graph (L1 before L2). This validates the architectural claim that "Children acquire interrogative competence in a fixed order: what → where → when → why → how → who."

3. **Schema compilation from taxonomy:** `SchemaCompiler` proves that a hand-authored taxonomy can be mechanically compiled into machine-usable artifacts (attn weights, HD vectors, gate indices). This validates the "taxonomy first, attention derived" architectural decision (ADR-001 in the read log).

4. **Cross-domain convergence detection:** `OmegaSignalBus.ATTRIBUTION_TAG` detects when two nodes share attribute keys at matching values — the structural encoding of cross-domain meaning equivalence. The compiler's attn_tensor derivation from `attribute_potentials` proves the attribute-key→signal-word mapping works.

5. **HD vector geometry for hierarchical routing:** The prefix-compositional `node_hvs.pt` generation ensures that taxonomy proximity = geometric proximity in HD space. This validates the "anchored axis HV" design (rejecting random axes).

### Integration Pathways

#### Direct Reuse (same code, new location)

| Legacy Module | New Location | Changes Needed |
|---|---|---|
| `omega_signal_bus.py` | `src/magi/signal_bus/omega_signal_bus.py` | Add coaching signal emission; add developmental staging hooks |
| `schema_compiler.py` | `src/magi/config/schema_compiler.py` | Update paths; add 7-dim attn_tensor output for hooks |
| `GYR_Coaching_Signal_v1.0.json` | `src/magi/config/coaching_signal_schema.json` | None — use as canonical schema |

#### Adaptation (reimplementation with same API)

| Legacy Module | New Location | Adaptation |
|---|---|---|
| `level1_resolver.py` | `src/magi/tokenization/interrogative_tokenizer.py` | Replace dictionary lookup with HF tokenizer + WH lexicon; keep 6W1H axis assignment and dependency-gated routing |
| `level2_associator.py` | `src/magi/memory/episodic_store.py` | Replace association graph with HD vector store; keep entity→node mapping pattern |

#### New Build (informed by legacy)

| New Component | Informed By | What to Carry Forward |
|---|---|---|
| `TrustGatedAxiomaticEngine` | `morph_defaults.gate_logic` per node + `morph_os_rgy_ptsd` | G/Y/R threshold formulas, ptsd_weight gating |
| `CognitiveSignalBus.tick()` | `OmegaSignalBus` + `InferenceCycleState` | 8-state cycle, EMA tracking, attribution convergence |
| `CurriculumController` | `worm_lineage` evolutionary sequence | Compartment activation order: pineal→alpha_1→omega_2→omega_3+salience→motor→DMN→alpha_inf→alpha_0 |
| `FrontalRouter` | `morph_os_attn_hooks` HR-01→HR-07 | Domain-family hook points for attention injection |
| `CoachingSystem` | `GYR_Coaching_Signal_v1.0.json` + `oral_verb_map` per node | Signal format, blame propagation (depth=2, decay=0.7), 9-state coaching per node |
| `LiveCompactor` | `psd_arrays` / `ptsd_arrays` pattern | Trust-graded importance scoring |

### What NOT to Rebuild

The following exist and work in the legacy ecosystem. Do NOT rebuild:

| Existing Tool | Lines | Purpose |
|---|---|---|
| `tools/omega_signal_bus.py` | ~197 | Signal bus with EMA tracking |
| `tools/reaction_engine.py` | 260 | Pattern co-activation, graceful degrade |
| `tools/self_teach.py` | 695 | Coherence-modulated self-learning |
| `tools/taxonomy_driver.py` | 335 | Taxonomy→generation param bridge |
| `tools/game/image_front.py` | 299 | Blob measurements→taxonomy slots |
| `tools/game/control_loop.py` | 245 | ACCEPT/DEFER/REROUTE/SUPPRESS routing |
| `tools/game/self_learning_loop.py` | 452 | gap_analyzer→dictionary→6W1H→retrain |
| `tools/game/training_loop.py` | 518 | BagOfWords→HD→slot attribution loss |
| `tools/game/evaluation.py` | 259 | Schema-alignment metrics |
| `tools/game/game_adapter.py` | 593 | Session loop, route(), ryg_gate() |
| `tools/game/substrate/hd_substrate.py` | ~200 | TorchHD: HashTable/Graph/Memory/BundleSequence |
| `tools/3d_generation/omega_state_runtime.py` | ~1600 | Full DIVE/SETTLE/COLLAPSE/EMIT cycle |

**Correct posture:** Understand each tool's API. Wire them together where disconnected. Extend minimally where gaps are real. Build new files only for what genuinely does not exist.

### Priority Integration Sequence

1. **Schema Compiler First:** Ensure `schema_compiler.py` runs against the current taxonomy and produces all 7 build artifacts. This is the foundation — everything else consumes these artifacts.

2. **Signal Bus Next:** Extend `omega_signal_bus.py` with coaching signal emission and developmental staging hooks. The bus is the runtime backbone.

3. **Level1Resolver → InterrogativeTokenizer:** Adapt the resolver's 6W1H axis assignment and dependency-gated routing into the new tokenizer. The resolver proves the pattern works.

4. **Gate Logic → Trust Engine:** Extract the per-node `gate_logic` formulas and `ptsd_weight` handling into `TrustGatedAxiomaticEngine`. The formulas are already written — they need to be made executable.

5. **Attn Hooks → FrontalRouter:** Upgrade HR-01 to HR-07 from 4-dim to 7-dim attn tensors. Map hook points to specific transformer block ranges. Wire into `FrontalRouter.get_effective_connectivity()`.

6. **Oral Verb Map → Coaching:** Wire the 9-state per-node coaching language (PRIMITIVE/INFERRED/OBSERVED × gap/unknown/full) into `coaching.py`. Stop inventing coaching text — the taxonomy wrote it.

---

## 4. File Relocation Summary

### Moved/Copied

| From | To | Reason |
|---|---|---|
| `origin/resources/*.json` (19 files) | `src/magi/config/regex/` | Regex/classifier JSON kit — proper home in config |
| `src/000/magi/config/default/uni_router_taxonomy_read_log.md` | `src/magi/config/` | Primary documentation for the taxonomy; belongs with the package config |
| `src/000/magi/config/default/uni_router_taxonomy_README.md` | `src/magi/config/` | Companion README for the taxonomy |

### Still in Legacy Locations (reference only)

| Path | Status |
|---|---|
| `src/000/magi/config/default/uni_router_taxonomy.json` | Canonical taxonomy source — keep here until schema compiler path is updated |
| `src/000/magi/config/default/uni_router_state.json` | Runtime state — keep here until Level2Associator path is updated |
| `origin/dictgen-0.1.0.dev0.tar.gz` | Archived build — keep for reference; already unpacked and documented |
| `origin/resources/` | Now empty of JSONs; keep directory for any future dumps |
