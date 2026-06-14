# uni_router_taxonomy.json — README

**Companion to:** `uni_router_taxonomy_read_log.md`  
**File described:** `parts/uni_router_taxonomy.json`  
**Schema version:** `3.1-taxonomy` (split from `3.0-design-b` on `2026-04-04`)  
**Last audit:** `2026-04-24T19:16+12:00`

---

## What this file is

`uni_router_taxonomy.json` is not a taxonomy in the ordinary sense — a flat list of named things.
It is a **compressed architecture bundle**: a single JSON artifact that encodes seven interleaved
concerns at once.

| Layer | What it contains |
|-------|-----------------|
| 1 — Knowledge tree | 435 nodes across 9 domain buckets. Recursive node records with `inherits_from`, `contributes_to`, and `attribute_potentials`. |
| 2 — Runtime gating policy | Every node carries `gate_default`, `gap_threshold`, and `morph_defaults.gate_logic` (G/Y/R threshold formulas, including `ptsd_weight`). |
| 3 — Cognition compartment model | 10 compartments (`omega_0` through `motor_output`) with anatomical primaries, topological metaphors, and the `worm_lineage` evolutionary sequence from 600 mya. |
| 4 — Signal bus specification | `omega_signal_bus`: 10 signal types, 40 Hz clock, full inter-compartment routing table with named transforms (`softmax_selection`, `candidate_generation`, `pattern_completion`, etc.), 8 inference-cycle states. |
| 5 — Tool registry | `tool_axiom`: 23 canonical tools including the pixel pipeline (016–021), pixel domain index, and `signal_bus_tool_map`. |
| 6 — Linguistic hierarchy | `english_hierarchy` (7 levels L1–L7), `linguistic_layers` (17 keys), `bash_6w1h_index` (13 sections mapping shell commands to 6w1h axes). |
| 7 — Agent/runtime metadata | `morph_os_attn_hooks` (injection hook points for transformer attention), `morph_os_native_functions` (colony bootstrap sequence), `morph_os_rgy_ptsd` (trust grading, psd/ptsd arrays, bash function mapping), `agent_manifest`. |

The schema self-describes its role: `"L0+L1 taxonomy only. Instance state (L2) and audit (L3) are in uni_router_state.json."`

---

## How to read this file

### Do not read it top-down

It is ~2 MB and 37 top-level keys. Top-down reading produces confusion — the 9 knowledge domain
trees are at the front and run for hundreds of kilobytes before you reach the architecture sections.

### Start here

```python
import json
with open("parts/uni_router_taxonomy.json") as f:
    t = json.load(f)
print(list(t.keys()))          # see all 37 top-level keys
print(t["schema"])             # purpose, version, layer contract
print(t["metadata"])           # 435 nodes, 1247 attributes, depth 5, 342 cross-links
```

### Key sections by intent

| If you want to understand... | Read this section |
|-----------------------------|------------------|
| Node structure (the template) | Any node under `foundations` or `physical_sciences` |
| Gating/confidence thresholds | Any node's `morph_defaults.gate_logic` |
| Coaching language per node | Any node's `oral_verb_map` (PRIMITIVE/INFERRED/OBSERVED × gap/unknown/full) |
| Brain compartment roles | `compartment_atlas` + `worm_lineage` |
| Signal routing between compartments | `omega_signal_bus.signal_routing_table` |
| Transformer attention injection | `morph_os_attn_hooks` |
| Trust/RYG/PTSD model | `morph_os_rgy_ptsd` |
| Tool pipeline | `tool_axiom` |
| Colony bootstrap sequence | `morph_os_native_functions.6w1h_instantiation` |

---

## The node template

Every taxonomy node (all 435) is an instance of the same 12-field template:

```json
{
  "node_id":            "01.00.05",
  "section":            "physical_sciences",
  "path":               "01.00.05",
  "depth":              3,
  "name":               "Fluid Dynamics",
  "description":        "...",
  "flag":               "PHY",
  "brain_compartment":  "omega_2",
  "gap_threshold":      0.4,
  "gate_default":       "Y",
  "attribute_potentials": { ... },
  "inherits_from":      ["01.00"],
  "contributes_to":     ["01.00.06", "applied_sciences.engineering"],
  "oral_verb_map":      { "PRIMITIVE": {...}, "INFERRED": {...}, "OBSERVED": {...} },
  "morph_defaults":     {
    "attn_tensor_default": [0.143, 0.143, 0.143, 0.143, 0.143, 0.143, 0.143],
    "strategy_weights":   { "G": {...}, "Y": {...}, "R": {...} },
    "gate_logic":         { "G": "confidence >= 0.70 AND ptsd_weight < 0.30", ... },
    "lock_propagation":   { "rule": "G-lock reduces uncertainty on contributes_to", "blocking_threshold": 0.5 },
    "6w1h_dependency_order": [...],
    "native_functions":   { "detect": "_text_to_signal", "anchor": "pineal" }
  }
}
```

**Important:** `attn_tensor_default` in the raw taxonomy shows `[0.143×7]` (uniform) for most nodes.
The compiled `main/build/attn_tensors.json` contains **real non-uniform weights** (362 unique patterns
across 435 nodes) derived from `attribute_potentials` by `schema_compiler.py`. Always use the compiled
artifact for routing — never the raw default.

---

## The signal bus is a transformer forward pass, mapped

The `omega_signal_bus` routing table is not decorative. It encodes the semantics of a transformer's
forward pass in compartment terms:

| Bus signal + transform | Transformer equivalent |
|------------------------|----------------------|
| `alpha_inf → alpha_1` via `softmax_selection` on `superposition_vector` (512-dim) | Attention softmax + weighted sum |
| `alpha_inf → alpha_1` via `candidate_generation` on `tensor_flow` | Key/query candidate generation |
| `alpha_1 → alpha_0` via `weighted_input` | Value-weighted projection |
| `alpha_0 → alpha_1` via `feedback_loop` | Residual connection |
| `omega_2 → alpha_inf` via `pattern_completion` | KV cache retrieval |
| `omega_3 → salience_network` via `boost_gain` on `conflict_flag` | Cross-attention or residual error signal |
| `dmn → alpha_0` via `context_for_decision` on `narrative_chunk` | Feed-forward layer (context integration) |
| `salience_network → all` via `broadcast_threshold` on `salience_gate` | Gated attention |
| `omega_0 → alpha_0` via `sigmoid` on `doubt_coefficient` | Uncertainty-modulated gating |

The 8 inference-cycle states (`state_0_idle` through `state_7_self_reference`) describe which
compartments are active at each phase of a single forward pass.

`omega_signal_bus.py` in `tools/` is the Python implementation. It currently handles:
`doubt_coefficient`, `salience_gate`, `conflict_flag`, `attribution_tag` via EMA, with a
ring-buffer event log. It does **not yet** implement `superposition_vector`, `narrative_chunk`,
`motor_command`, or `self_reference_loop`.

---

## The compartment model

The 9 active compartments form a real evolutionary sequence (`worm_lineage`):

```
600 mya  pineal          light detection [0,1]       — ur-visual anchor
500 mya  alpha_1         selection (basal ganglia)
400 mya  omega_2         logging/memory (hippocampus)
350 mya  omega_3+sali    conflict + gating (amygdala + ACC)
200 mya  motor_output    execution
100 mya  dmn             narrative integration
 60 mya  alpha_inf       possibility generation (LPFC)
         alpha_0         decision actor (SMA)
         omega_0         primal doubt (PAG)
```

**Why this matters for routing:** A node's `brain_compartment` tells you which part of the
inference cycle it belongs to. `alpha_inf` nodes should generate candidates. `omega_2` nodes
should log and consolidate. Routing hops that land in different compartments should behave
differently — this is not yet implemented in `generator.py` or `game_adapter.py`.

---

## Fields every script currently ignores

The following fields exist on every node in `main/build/node_table.json` and are read by
**zero scripts** in `main/src/`:

| Field | What it is | Integration opportunity |
|-------|-----------|------------------------|
| `oral_verb_map` | 9-state coaching language: 3 inference levels × 3 gap states. Written in plain English per node. | `_coach_react()` in `game_adapter.py` should pull coach text from here, not invent it. |
| `brain_compartment` | Which cognitive region owns this node | `hop_chain()` behaviour should vary: `alpha_inf` = expand candidates, `omega_2` = record and settle |
| `morph_defaults.strategy_weights` | G/Y/R each weight deterministic/probabilistic/morphological response | Weight hint generation in coach output by gate colour |
| `morph_defaults.gate_logic` | Exact G/Y/R threshold formulas including `ptsd_weight` | Replace `game_adapter.py` approximation with node's own formula |
| `morph_defaults.lock_propagation` | G-lock on this node reduces uncertainty on `contributes_to` targets | Session-level confidence cascade after G-gate turns |
| `morph_defaults.6w1h_dependency_order` | Canonical axis traversal order for this node | Replace `argmax` in `hop_chain()` with node's declared order |
| `flag` | Domain type: PHY / BIO / MED / APP / GAI / HUM / FRM / INT | Curriculum sequencing, session audit labels, model card skew reporting |
| `attribute_potentials` | Per-node domain attributes with base/range/type | Training signal prioritisation (what to teach next per domain) |

The `morph_defaults.gate_logic` formulas also reference `ptsd_weight` — a trust/avoidance signal.
This has no source yet in the runtime. The `morph_os_rgy_ptsd` section specifies per-session
`psd_arrays` and `ptsd_arrays` that should provide it, but they are not instantiated anywhere.

---

## Known structural gaps in the taxonomy itself

| Gap | Location | Notes |
|-----|----------|-------|
| `formal_sciences.logic` (05.04) is structurally incomplete | `node_table.json` | Missing `inherits_from`, `brain_compartment`, `gate_logic`, `oral_verb_map`. Only known broken node. |
| `parsed_embeddings.tokens` is stale | Top-level key | Tokens from v2 schema text — schema is now v3.1. Does not affect routing. |
| `pixel_cluster[4]` in tool 016 — 4 values undefined | `tool_axiom` | Three candidate interpretations: spatial [x,y,r,density], photometric [hue,sat,lum,edge], radiometric [R,G,B,var]. Probably two separate vectors. |
| No phoneme/audio tools | `tool_axiom` | Tools 022–025 planned but not present. |
| Naming drift: `arts_and_humanities.philosophy` vs hook path `06_PHILOSOPHY_AND_ETHICS` | `morph_os_attn_hooks` | Carryover from earlier naming scheme. Does not break routing. |
| `morph_os_attn_hooks` attention tensors still use old 4-dim format [WHAT,WHERE,WHEN,WHY] | Hook points HR-01 to HR-07 | Current system uses 7-dim [WHAT,WHERE,WHEN,WHY,WHO,HOW,WHICH]. Hook tensors need updating to match. |
| `agent_manifest.oral_verb_space` is empty | `agent_manifest` | Placeholder — oral_verb content lives on individual nodes instead. |
| `lint_config._populated: false` | `lint_config` | Stub — rule set not yet defined. |

---

## The morph_os_attn_hooks section

This section defines **injection points** for biasing a transformer's attention heads based on
which taxonomy domain is active. Each hook point (`HR-01` through `HR-07`) specifies:

- `uni_router_path` — the taxonomy node being anchored
- `attn_tensor` — attention weights to inject at that hook (currently 7-dim but with 0.143 for WHO/HOW/WHICH)
- `gpt_compartment` — storage path for the context window assignment
- `storage_type` — `meta` / `domain` / `taxa` / `interdisciplinary`

`attn_tensor_domain_keys` extends this to domain families (meta_cognition, physics, biology,
ecology_electrostatic, formal_systems, ethics_creation), each mapped to a `gpt_context_window` slot.

The `morph_os_native_functions.6w1h_instantiation` bootstrap sequence (step 2) explicitly calls:
`initialize_attn_biases_from_uni_router_hooks` using these hook IDs. This is the designed
pathway from taxonomy → transformer attention injection. It has not been implemented in Python yet.

---

## The RYG / PTSD trust model

`morph_os_rgy_ptsd` defines a full trust grading system that is deeper than the R/Y/G routing gate:

| Level | Name | RYG default | ptsd_sensitivity |
|-------|------|-------------|-----------------|
| 0 | queen | red | write |
| 1 | inner_omega | yellow | read |
| 2 | split_omega | yellow | read_only |
| 3 | alpha_worker | green | none |
| 4 | scout | green | none |

`psd_arrays` (positive signal history) and `ptsd_arrays` (avoidance/failure history) are specified
per user at `/var/gpt/colony/users/$user_id/`. These arrays are the source of `ptsd_weight` in the
node gate logic formulas. **They are not yet instantiated anywhere in the current Python runtime.**

`bash_function_mapping.6w1h_to_bash` maps each axis to an extended shell command
(e.g. `what → which_attributed`, `why → grep_context`, `where → find_taxonomic`) with inline
bash implementations. These are the operational tools of the taxonomy at shell level.

---

## The morph_bridge section

`morph_bridge` documents how legacy tools map into the colony schema:

| Legacy function | New role | 6w1h anchor |
|----------------|----------|-------------|
| `infer_system_type()` | `attn_bias_initializer` | what |
| `map_system_type_to_hierarchy()` | `split_omega_assigner` | where |
| `scan_system_functions()` | `alpha_worker_scanner` | how |
| `build_function_catalog()` | `psd_array_generator` | what |
| `track_code_links()` | `attribution_link_extractor` | why |
| `browse_hierarchical_inventory()` | `colony_mind_browser` | where |
| `show_health_dashboard()` | `ptsd_monitor` | when |

`infer_attn_bias_from_taxonomy` maps system type strings (e.g. `"Intelligence"`, `"Game Systems"`)
to 4-value attn bias vectors. Note: these are 4-dim (pre-6w1h), not 7-dim — stale from an earlier
version of the schema. They are useful as domain-level priors but need a 7-dim extension.

---

## Existing tools that implement this (do not rebuild)

The read_log's 12:38 pass corrects an earlier audit that missed these:

| File | Lines | What it implements |
|------|-------|--------------------|
| `tools/omega_signal_bus.py` | ~197 | `OmegaSignalBus` — EMA doubt, salience gate, ring-buffer log |
| `tools/reaction_engine.py` | 260 | `ReactionEngine` — pattern co-activation, ReactionResult, graceful degrade |
| `tools/self_teach.py` | 695 | `SelfTeachEngine` — coherence-modulated LR, interference penalty, weight entropy |
| `tools/taxonomy_driver.py` | 335 | `TaxonomyDriver` — loads taxonomy → generation params, domain_temperature() |
| `tools/game/image_front.py` | 299 | `measurement_report_to_sample()` — blob measurements → taxonomy node_id slots |
| `tools/game/control_loop.py` | 245 | `resolve_slots()` — ACCEPT/DEFER/REROUTE/SUPPRESS from gate_index + relation_graph |
| `tools/game/self_learning_loop.py` | 452 | gap_analyzer → dictionary_lookup → sixw1h_expand → retrain |
| `tools/game/training_loop.py` | 518 | BagOfWordsEncoder → HD query → slot attribution loss → Adam |
| `tools/game/evaluation.py` | 259 | Task metrics + schema-alignment metrics (gap_coverage, blind_spot_rate, etc.) |
| `tools/game/game_adapter.py` | 593 | Session loop, route(), ryg_gate(), gap pairs |
| `tools/game/substrate/hd_substrate.py` | ~200 | TorchHD — HashTable/Graph/Memory/BundleSequence at D=10000 |
| `tools/3d_generation/omega_state_runtime.py` | ~1600 | Full OmegaStateRuntime — DIVE/SETTLE/COLLAPSE/EMIT, InferenceCycle |

**Correct posture:** wire existing tools together where disconnected. Extend minimally where real
gaps exist. Build new files only for what genuinely does not exist.

---

## 6W1H is hierarchical and potentially infinite — not 7 flat equal channels

This is the most commonly regressed understanding of the uni_router. Record it clearly.

### The dependency structure

```
L1 — Primitive observation axioms (no dependencies; can be asked of ANYTHING):
  WHAT   → identity / definition / entity
  WHERE  → spatial / contextual position
  WHEN   → temporal position / sequence

L2 — Derived relational axes (require L1 results first):
  WHY    depends_on [WHAT, WHERE]   → causal explanation of entity-in-context
  WHO    depends_on [WHERE]         → agent within a context
  HOW    depends_on [WHAT, WHEN]    → process by which entity changes over time
  WHICH  depends_on [WHAT, WHERE]   → discriminant selection among entities-in-context
```

L2 axes are **not parallel to L1**. WHY cannot be answered without first knowing WHAT and WHERE.
HOW cannot be answered without first knowing WHAT and WHEN. Treating all 7 as equal-weight
hypervector channels destroys this structure — L2 scores must be gated by L1 confidence.

### Why it is infinite

L2 results can be re-queried with L1 axes, generating L3+:

```
WHY of HOW  → why this process and not another (selection pressure / optimisation)
WHAT of WHY → the nature of a causal mechanism (reductionist decomposition)
WHERE of HOW → spatial locus of a process (localisation)
WHO of WHY  → agent that caused a cause (causal chain upward)
... recurse indefinitely
```

The recursion does **not float off into abstraction**. It bottoms out at taxonomy nodes carrying
real numeric `attribute_potentials` with physical units — the **measurable grounding floor**:

| Anchor node | Name | Key measurable attributes |
|-------------|------|--------------------------|
| 01.00.00 | Classical Mechanics | mass, momentum, force, energy, work |
| 01.00.02 | Electromagnetism | electric_charge, magnetic_field_strength, capacitance |
| 01.00.11 | Acoustics | frequency_hz, amplitude_db, resonance, spectral_centroid_hz |
| 01.00.10 | Optics | refractive_index, reflectivity, wavelength, polarization |
| 02.02.11.00 | Vision | visual_acuity, spectral_sensitivity, temporal_resolution |
| 02.02.11.01 | Audition | hearing_range, frequency_discrimination, echolocation |
| 04.04.01.01 | Phoneme Primitives | frequency_hz, amplitude_db, f0_hz, formant_F1/F2/F3_hz |

Any physical entity MUST satisfy Classical Mechanics. Any communicating entity MUST satisfy
Acoustics or Optics. These are mandatory domain intersections — the 6W1H recursion stops when it
lands on a node with real units. That is "limited to common structures."

### Cross-domain convergence: morpheme = phoneme

Phoneme Primitives (04.04.01.01) and Acoustics (01.00.11) share 4 **identical** attribute keys
with the same base values, ranges, and units:

```
frequency_hz         base=1000.0  range=[20, 20000]   unit='hertz'
amplitude_db         base=60.0    range=[0, 140]       unit='decibels'
spectral_centroid_hz base=2000.0  range=[50, 10000]    unit='hertz'
zero_crossing_rate   base=0.1     range=[0, 1]         unit='normalized'
```

This is the structural encoding of "morpheme = phoneme when attributed to the same entity pathway."
When the model routes a linguistic token (04.xx path) and an acoustic signal (01.xx path) to nodes
sharing these attribute keys at the same values, **the system has detected cross-modal meaning
equivalence** — not because it was told "a phoneme is a sound" but because the attribute vectors
converge at shared measurement anchors. The same principle holds for visual morphemes (Optics) and
proprioceptive signals (Classical Mechanics).

Biosemiotics (08.08) sits above all of these as the **abstraction layer**: `meaning_construction`,
`code_duality`, `umwelt_sensitivity` — the point where cross-modal convergence becomes meaning.

### What this means for the 2063-attribute space

Probe across all 438 nodes found 2063 unique `attribute_potential` key types:
- 1955 are unique to a single node — domain-specific measurable signatures
- 4 are universal meta-attributes on all 37 domain roots (domain_depth, cross_domain_relevance, complexity, abstraction_level)

The 1955 unique keys are NOT gaps — they are the expressive power of the taxonomy. Each domain
has its own observable phenomena. The uni_router's job is to route a query to the node whose
attribute signature best matches what the query is actually measuring, regardless of which
domain surface it arrived from.

### Implications for routing (fix-probe-taxonomy)

Current `channel_weighted_scores()` in `training_loop.py` divides D=10000 into 7 equal slices.
Correct routing respects the hierarchy:

```
Step 1 — L1 probes (parallel, unconditional):
  what_score  = cosine(bind(query_hv, what_axis_hv), node_hvs)
  where_score = cosine(bind(query_hv, where_axis_hv), node_hvs)
  when_score  = cosine(bind(query_hv, when_axis_hv), node_hvs)

Step 2 — L2 probes (soft-gated by L1):
  why_score   = ... * sigmoid(what_score * where_score - threshold)
  who_score   = ... * sigmoid(where_score - threshold)
  how_score   = ... * sigmoid(what_score * when_score - threshold)
  which_score = ... * sigmoid(what_score * where_score - threshold)

Step 3 — Composite per-node score using attn_w[node, 7]
```

The signal_bus `doubt_coefficient` (omega_0 → salience_network) is the runtime analog of this
gate: low L1 confidence propagates doubt before any L2 inference is attempted.

### Implications for gap_analyzer

`tools/gap_analyzer.py` currently sees only L1–L6 linguistic surface (regex). A taxonomy-aware
gap analyzer should:
1. Route text through HD encoder → top-k node_ids
2. Read each matched node's `attribute_potentials`
3. Compare attributed potentials against what the node declares measurable
4. Flag as a gap: attribute keys at default `base` value when context implies they should be known
5. Apply 6W1H hierarchy: L1 gaps block L2 inference — surface those first

---

## Architectural decisions recorded here

**ADR-001 (implied):** Taxonomy first, attention layer derived. Not architecture-first with taxonomy
as decoration. Consequence: attn_tensors are grounded in attribute_potentials, not learned.

**ADR-002 (implied):** Anchored 6w1h axis HVs, not random. Axis HVs derived from bundles of nodes
with dominant attribution per axis. Hierarchy gravity preserved through prefix-compositional node HVs.
Random axes rejected: they violate hierarchical gravity. (See read_log 2026-04-24T09:27.)

**ADR-003 (implied):** Hierarchical inheritance as proof mechanism. G-gate proof = model routes novel
entity through parent chain and inherits attributes never explicitly trained. (See read_log 2026-04-24T09:37.)

**ADR-004 (implied):** GGUF as milestone export format. Python generation loop for dev inference.
GGUF is the portable handoff artifact. (See read_log 2026-04-24T10:25.)

**ADR-005 (explicit, 2026-04-24T18:19):** 6W1H is a 2-level dependency hierarchy with infinite
recursive depth, grounded at measurable physical/anatomical/mathematical constant nodes. It is NOT
7 flat equal channels. L2 axis scores must be gated by L1 confidence. Cross-domain meaning
equivalence is detected via shared attribute_potential keys at matching numeric values, not by
explicit cross-reference. (See read_log 2026-04-24T18:19.)

These should be formalised as `docs/adr/ADR-00x.md` files — they are currently implicit in the read_log.

---

## The overlooked potential: 6W1H as infinite cross-domain sensory pipeline

**Recorded: 2026-04-24T18:30**

This section records a synthesis that has been present in the taxonomy since v3.1 but never
connected to the implementation. The components have all been built. The integration was overlooked.

### The core insight

6w1h is not 7 flat equal channels. It is a **hierarchically recursive attribution engine** that:

1. Bottoms out at measurable physical constants (the grounding floor)
2. Converges cross-domain via shared `attribute_potential` keys at matching numeric values
3. Deepens recursively — L2 results can be re-queried with L1, generating L3, L4, ... without limit
4. Uses **cosine similarity between attribute vectors** as the inferential routing signal

The **uni_router always contained the full multimodal surface**. It was present, it just was not used:
- `tool_axiom` pixel pipeline tools (016–021): vision routing was designed in
- `tool_axiom` phoneme tools (022–025): audio routing was planned (absent but specified)
- `omega_signal_bus` signals `pixel_vector` and `phoneme_vector`: cross-modal signals exist on the bus
- Acoustics node (01.00.11) and Phoneme Primitives (04.04.01.01) share identical attribute keys at matching values: `frequency_hz`, `amplitude_db`, `spectral_centroid_hz`, `zero_crossing_rate`

**Text and meaning are the current focus — not vision or audio yet.** But the routing engine
already knows that a phoneme is an acoustic signal, because both nodes declare the same measurable
attributes. When text refers to sound (pitch, volume, resonance), the cosine similarity between
the query's attribute vector and Acoustics / Phoneme Primitives will converge naturally.

### How each attention head becomes a sensory pipeline

Current state: 7 axes are scored as equal-weight flat channels.

Target state: each attention head is a **domain-specialized sensory channel**, aliased against
known domain structures for coherence, with L1→L2 dependency gating:

```
HOP CHAIN STRUCTURE (with dependency gating):

Step 1 — L1 probes (unconditional, parallel):
  what_score  = axis_projected_score(query_hv, WHAT_axis_hv, node_hvs)   → entity/identity
  where_score = axis_projected_score(query_hv, WHERE_axis_hv, node_hvs)  → context/location
  when_score  = axis_projected_score(query_hv, WHEN_axis_hv, node_hvs)   → temporal

Step 2 — L2 probes (soft-gated by L1 confidence):
  why_score   = f(query, WHY)   * sigmoid(what_score * where_score - θ)  → causal
  who_score   = f(query, WHO)   * sigmoid(where_score - θ)               → agent
  how_score   = f(query, HOW)   * sigmoid(what_score * when_score - θ)   → process
  which_score = f(query, WHICH) * sigmoid(what_score * where_score - θ)  → discriminant

Step 3 — Composite per-node score using node's attn_w[7]:
  score[n] = Σ_k  attn_w[n,k] * axis_score_k * node_hvs[n] @ axis_hvs[k]
```

Why this matters: **L2 reasoning requires L1 anchoring**. If you don't know WHAT something is
(low `what_score`), you cannot know WHY it behaves as it does. The dependency gate encodes this
cognitive reality directly into the routing math.

### Cross-domain inferential routing via attribute vectors

The 2063 `attribute_potential` keys are the **expressive vocabulary of the taxonomy's domains**.
Each domain has a unique signature of measurable phenomena. When two nodes share a key at
matching values, the system can infer cross-domain meaning equivalence:

```
Acoustics (01.00.11):         { frequency_hz: 1000, amplitude_db: 60, spectral_centroid_hz: 2000 }
Phoneme Primitives (04.04.01.01): { frequency_hz: 1000, amplitude_db: 60, spectral_centroid_hz: 2000 }
→ cosine_similarity(attrVec_Acoustics, attrVec_PhonePrim) → 1.0
→ omega_signal_bus.emit(attribution_tag, [01.00.11, 04.04.01.01], "cross_domain_equivalence")
```

This is how the system detects "morpheme = phoneme when attributed to the same entity pathway" —
not by being told, but because the attribute vectors converge at shared measurement anchors.

**Biosemiotics (08.08) sits as the abstraction layer above all convergence points**: `meaning_construction`,
`code_duality`, `umwelt_sensitivity` — the point where cross-modal convergence becomes meaning.

The `omega_signal_bus` is the runtime medium for this: `attribution_tag` signals carry the
cross-domain convergence events. `conflict_flag` fires when two domains compete for the same
attribute. `doubt_coefficient` decays as convergence confidence grows.

### Each attention head deepens and interconnects across common structures

The taxonomy's `contributes_to` graph (342 interdisciplinary links) is the **cross-head
interconnection map**. When node A `contributes_to` node B, a hop from A should bias B's axis
weights upward in the next hop. This is the "recursive scale around common/constant structures"
the design always implied:

```
Physical Sciences (01.xx)
  └─ Acoustics (01.00.11) contributes_to → Phoneme Primitives (04.04.01.01)
                          contributes_to → Audition (02.02.11.01)
                          contributes_to → Music Theory (07.xx)

When query routes to Acoustics, the next hop should bias toward
any node that shares attribute_potential keys — across linguistics,
biology, and arts_and_humanities simultaneously.
```

This is 6w1h deepening across heads: one axis (HOW for process/mechanism) in Acoustics deepens
into the HOW axis in Phoneme Primitives (same attributes, same values, different domain surface).

### The alias_map as back-translation bridge

`main/build/alias_map.json` (1406 entries: word → node_id) is the bridge between:
- LLM token space (`<think>` block words)
- Taxonomy node space (node_id → attn_w → 7-dim axis signal)

The full integration loop:
```
Game sessions → <think>/<tool> JSONL
    ↓
alias_map[word] → node_id → attn_w[node_id] = 7-dim axis attribution vector
    ↓ 
Sum attribution vectors across all <think> tokens → session axis profile
    ↓
LoRA fine-tune signal embedded: which axes were most active during game play
    ↓
LoRA δW → decode most-activated token directions → alias_map back-translation
    ↓
Updated axis_hvs for the nodes most activated in game sessions
    ↓
Next hop chain uses updated axis_hvs → routing reflects game-learned knowledge
```

This loop closes the gap between: "game sessions teach the model" and "the HD routing layer
reflects what was learned." Without alias_map back-translation, game sessions update LoRA
weights but the HD routing layer never learns. With it, both update together.

### What this means for the active frontier

The current implementation gap (2026-04-24) in order of dependency:

| Priority | What | Why now |
|----------|------|---------|
| 1 | L1→L2 dependency gating (`l1-gated-l2-axis-scoring`) | Without this, 7 flat axes produce false confidence — L2 axes fire without L1 grounding |
| 2 | Node-declared axis order (`l1-hop-bootstrap`) | morph_defaults.6w1h_dependency_order already written per node — use it |
| 3 | oral_verb_map coach wiring (`oral-verb-map-coach`) | Coaching language written per-node per-confidence-level — stop inventing it |
| 4 | Compartment-aware hop chain (`compartment-aware-hop-chain`) | alpha_inf/omega_2/salience have declared roles; respect them |
| 5 | Attribute-vector cross-domain bridge (`attribute-cosine-inferential`) | The inferential signal — attribute keys at shared values ARE the cross-domain meaning |
| 6 | Signal bus wiring (`signal-bus-doubt-wiring`) | omega_signal_bus.py exists and works; doubt/salience/conflict not yet connected to inference |
| 7 | LoRA back-translation (`gguf-lora-weave-back`) | The full weave-in loop — game sessions → LoRA → alias_map → HD axis update |
| 8 | Attention hook sensory pipeline (`attn-hook-sensory-pipeline`) | HR-01 to HR-07 domain bias hooks — biases the attention head toward known domain structure |

The taxonomy was always the full system. The routing engine, the signal bus, the compartment model,
the oral verb coaching language, the 6w1h dependency graph, the attribute_potential convergence
mechanism — all designed. The implementation surface is now clear.

---

## How the compiled artifacts relate to this file

```
parts/uni_router_taxonomy.json
        │
        ▼
main/src/compiler/schema_compiler.py
        │
        ├── main/build/node_table.json        435 flat node records (all fields including unused ones)
        ├── main/build/attn_tensors.json       435 non-uniform [7] weight vectors (REAL, not defaults)
        ├── main/build/gate_index.json         {node_id: {gate_default, gap_threshold}}
        ├── main/build/relation_graph.json     {node_id: {contributes_to: [...]}}
        ├── main/build/slot_definitions.json   attribute_potentials per node
        ├── main/build/node_hvs.pt             prefix-compositional HD vectors D=10000
        └── (4 more artifacts)
```

If `uni_router_taxonomy.json` changes, re-run `schema_compiler.py` to regenerate all build artifacts.
Never edit `main/build/` files by hand.

---

## The full pipeline: gap graph → LoRA pack → re-distillation

**Recorded: 2026-04-24T19:31**

This is how GGUF embeddings, attention tensors, HD vectors, 6W1H recursion, and LoRA
fine-tuning converge into one verifiable iteration loop.

### Why LoRA is the right mechanism

LoRA freezes broad knowledge, fine-tunes only targeted layers via low-rank adapters
(δW = B × A), and generalises — not memorises. If training is coherent on structured data,
the fine-tuned model infers correctly on unseen examples in the same domain. We direct this
with taxonomy precision via: gap measurement → targeted dataset → weighted loss → routing check.

### Four probes = the gap graph

| Probe | Source | What it measures |
|-------|--------|-----------------|
| Embedding alignment | `token_embd` × `alias_map` × `node_hvs` | Does the model's token vector point toward the taxonomy's placement of that concept? |
| Axis alignment | `attn_head_activations` × `attn_tensors[7]` × 7 hook seeds | Does the dominant head match the node's declared 6W1H axis? 7 seeds × recursive 6W1H depth = full coverage. |
| Routing failures | `game_run JSONL` where `gate == "R"` | Which node chains confirmed failed in live inference? |
| Salience weakness | `session JSONL` where `salience_gate < 0.4` | Which nodes had weak confidence during live inference? |

Output: `gap_graph = {node_id: {embed_gap, axis_gap, route_gap, salience_gap, depth}}`

### Dataset generation via 6W1H at depth

For each gap node:
- L1 first (WHAT/WHERE/WHEN) — unconditional, establishes entity grounding
- L2 next (WHY/WHO/HOW/WHICH) — only after L1 for this node is in the training set
- Cross-domain bridges — only for node pairs sharing `attribute_potential` keys at matching values
- L3+ recursive: WHY of HOW, WHAT of WHY, etc. — stop when reaching a node with real-unit attributes

Training pairs include `<think>` blocks tracing the hop chain. The routing trace is the
coherence signal — not the text.

### LoRA with taxonomy-weighted loss

```python
hop_loss_weight = attn_tensors[node_id][dominant_axis_for_this_hop]
```

`tools/game/training_loop.py` already has `slot_attribution_loss` — needs wiring to
`attn_tensors[7]` per node. One connection.

### Translation check before re-distillation

The invariant is routing structure, not text. Gate == G on routing check means the attribute
structure was learned. "Garbage text" at this stage is not fine — routing coherence precedes text
coherence if the generated text coherence isnt ok something is wrong with the router. Re-distillation produces a variant using the learned routes as its inference backbone.

### Iteration loop

```
Score GGUF → gap_graph → 6W1H dataset for highest-gap nodes
  → LoRA fine-tune (taxonomy-weighted loss)
    → routing check (same structure, gate R→Y/G)
      → merge + GGUF export + model card (which nodes filled)
        → score new GGUF → next gap_graph → repeat
```

Each pass fills one depth layer. L1 grounding before L2 derivation before cross-domain bridges
before recursive depth. The convergence is measurable — taxonomy and model weights are aligned
when `embed_gap < threshold` AND `gate == G` on all target nodes.

### Infrastructure already present in tools/gguf/

`merge_and_export.py`, `export_base_to_gguf.py`, `train_with_unsloth.py` — already work.
3-4 rewrites close the loop: `gguf_to_scratchpad.py` (taxonomy domain routing),
`training_data_generator.py` (6W1H traversal), `evaluation_engine.py` (4 probes),
`train_with_unsloth.py` (taxonomy-weighted loss).

---

## gguf_to_scratchpad.py — Current state and correct architecture

**Audited: 2026-04-24T19:16** (see read_log entry at that timestamp for full detail)

`tools/gguf/gguf_to_scratchpad.py` seeds `scratch_pad.json` with GGUF tensor statistics and
probe domain scores. It is structurally correct as a concept — weight statistics from a compiled
model should inform the scratchpad. But it has a fundamental problem: **every domain assignment
bypasses the taxonomy**.

### What is wrong

| What | Problem |
|------|---------|
| `HOOK_DOMAIN_MAP` (6 entries) | Static map: hook name → hardcoded string (`"neural_network"`, `"mathematics"`). Ignores the 7 hook points in `control_surfaces.json` that already map taxonomy paths to domain families. |
| `PROBE_TO_SCRATCH` (10 entries) | Static map: probe filename → hardcoded bucket. `"Biology"` → `"neural_network"` has no taxonomy basis. Biology is `life_sciences`, `brain_compartment: omega_2`. |
| `role_to_domain` (9 entries) | Static map: GGUF tensor role → bucket. Every `attn_*` → `"neural_network"`. Ignores `attn_tensor_domain_keys.domains` in `control_surfaces.json`. |
| Static bucket list | `["neural_network", "mathematics", "analysis", "semantic_systems", "general", "planning"]` — 6 hand-rolled strings, not derived from the 9 taxonomy domain trees or 10 compartments. |
| Stale paths | `_PROBE_DIR` and `_GGUF_PATH` → `~/Trainer/Models/Morph0.1-10m-Babble/...` (prior environment). `_VARIANTS` → `tools/gguf/variants/` (wrong; scratchpad lives in `main/dist/`). |
| Hardcoded stats | Global anchor has `"tensors": 290, "blocks": 24, "params": 494032768` hardcoded from the original probe model. |

### What it should do instead

**Step 1 — Probe attention heads first (not last):**

Load `main/build/control_surfaces.json` → `morph_os_attn_hooks.attn_tensor_domain_keys.domains`.
This gives 6 domain families (meta_cognition, physics, biology, ecology_electrostatic,
formal_systems, ethics_creation), each with a `gpt_context_window` slot and an `attn_tensor`.
Map GGUF `blk.N.attn_*` tensors to these domain families by block index range — early blocks
bias toward foundational/metaphysics hooks (HR-01), later blocks toward physics/bio/formal.

The 7 hook points (HR-01 through HR-07) in `morph_os_attn_hooks.uni_router_attr_hooks` give
the exact taxonomy paths: `00_FOUNDATIONS.00_METAPHYSICS`, `01_PHYSICAL_SCIENCES.00_PHYSICS`,
etc. Use `_norm_hook_path()` (already implemented in `generator.py`) to match tensor block
roles to these paths. This replaces both `role_to_domain` and `HOOK_DOMAIN_MAP`.

**Step 2 — Read session JSONL for live routing signals:**

`main/dist/sessions/session_*.jsonl` — each `role: "model"` turn has a `cot_trace` with:
`node_id`, `compartment`, `salience_gate`, `conflict_flag`, `cycle_state`.

- Nodes with `salience_gate >= 0.7` and no `conflict_flag` → `type: "session_anchor"` entries
  (confirmed inference anchors from the last N turns).
- Nodes with `conflict_flag: true` → `type: "routing_conflict"` entries (low TTL — these are
  transient uncertainty signals, not stable anchors).

**Step 3 — Read game run JSONL for confirmed gate history:**

`main/data/guides/game_run_*.jsonl` — each record has `gate` (R/Y/G), `pred_node`, `top3`,
`cot_trace`.

- `gate == "G"` records → `type: "game_confirmed_route"` entries. The `pred_node` with
  `top3` scores gives the confidence distribution. High weight (TTL=20).
- `gate == "R"` records → `type: "routing_gap"` entries. Low weight (TTL=3). The scratchpad
  should surface these so the next inference cycle avoids confirmed-failure routes.

**Step 4 — Use taxonomy flag + compartment as domain key (not hardcoded strings):**

Look up each probe domain name in `node_table.json` by section name. Read `flag` and
`brain_compartment`. Use `brain_compartment` as the scratchpad domain key — this is
taxonomy-grounded, not arbitrary. `omega_2` entries are logging/memory; `alpha_inf` entries
are possibility generation; `salience_network` entries are gating signals.

**Step 5 — Derive all tensor stats from the actual GGUF (never hardcode):**

Compute `tensor_count`, `block_count`, `param_count`, `dtype_distribution` from the
`GGUFReader` output. Write computed values into the report. The global anchor must reflect
the model being processed, not a prior model.

### Where the work already done connects

`generator.py` already has:
- `attn_hook_map` loaded from `control_surfaces.json` — the 7-hook domain bias lookup that
  `gguf_to_scratchpad.py` should use instead of `HOOK_DOMAIN_MAP`
- `_norm_hook_path()` / `_match_hook(nid)` — the hook path normalization that maps between
  taxonomy node paths and GGUF tensor naming schemes
- `OmegaSignalBus.recent_log()` — ring buffer of attribution_tag events = hot scratchpad seeds

The session JSONL that `gguf_to_scratchpad.py` should read is produced by the same
`generator.py` → `game_adapter.py` pipeline. The scratchpad seeder and the generator share
the same taxonomy as their domain authority. The domain strings in scratchpad entries should
be the same strings that the routing engine uses to identify nodes — i.e., taxonomy path
components and compartment names, not arbitrary English labels.

### Key clarification: 7 is a multiplier, not a limiter

The 7 hook points (HR-01 through HR-07) are **entry seeds into infinite recursive potential**.
They are not 7 finite domain slots. Each hook is an anchored entry point into the 6W1H
attribution hierarchy — and because 6W1H is recursively expandable (L2 results can be
re-queried with L1 axes, generating L3, L4, ... without limit, grounded at measurable
physical constant nodes), the 7 hooks × recursive 6W1H depth = full coverage of any
entity, object, or concept the model encounters.

The question "is 7 enough to map every GGUF block?" is the wrong question. The correct
framing: when the model processes any input through the GGUF, the resulting attention
activations trace a path through the 6W1H hierarchy. That path's L1 anchors (WHAT, WHERE,
WHEN) hit taxonomy nodes. Those nodes carry `brain_compartment` and `attribute_potentials`.
The 7 hooks are the entry seeds — they fire and the 6W1H recursion multiplies from there.

Each GGUF tensor block is not assigned to a static domain. It participates in whichever
6W1H axis is dominant for the query at that depth of the network. The `attn_tensor_domain_keys`
gives the initial domain family bias per hook — but as the inference deepens through layers,
the attribution follows the 6W1H structure recursively. Block N's domain is not a property
of block N; it is a property of the query routed through block N via the hook entry points.

This means the scratchpad entries derived from GGUF blocks should carry: the hook entry point
that was active (HR-01 through HR-07), the 6W1H axis chain that was traversed from that entry,
and the confidence/salience at each recursive depth — not a hardcoded domain string.

---

## ADDENDUM: Generative Language Model Architecture (2026-04-25)

**Discovery session:** The taxonomy was intended not just as a routing classifier but as the reasoning substrate for a **generative language model** — essentially a GPT-style decoder that uses taxonomy cross-attention as chain-of-thought.

### What was built (v043)

**Architecture:** `TaxonomyGPT` in `main/src/taxonomy_gpt.py`
- Decoder-only transformer (like GPT-2/3)
- Each layer: causal self-attention + cross-attention to taxonomy nodes + FFN
- Frozen taxonomy node_hvs [435, 10000] as KV store
- Autoregressive next-token prediction
- ~18M–40M parameters (3–6 layers configurable)

**Training:** Language modeling loss (cross-entropy)
- Taxonomy vocab (~2138 words from alias_map + attributes)
- Alias embeddings seeded from node HVs
- Standard AdamW + warmup

**Status:** Smoke test passed (1 epoch, 50 samples, loss 6.47). Generates tokens.

### Critical gap: Missing taxonomy constraints

**Problem:** Free learned attention can hallucinate (e.g., "gravity doesn't exist" if it helps the loss).

**Required constraints NOT yet implemented:**

1. **Attribute-gated attention** (sparse candidates):
   - Only attend to nodes with matching `attribute_potentials`
   - Can't attend to Acoustics when talking about gravity (no shared attributes)

2. **6W1H sequenced reasoning** (L1→L2 dependency gating):
   - L1 heads (WHAT/WHERE/WHEN) must ground first
   - L2 heads (WHY/WHO/HOW/WHICH) gated by L1 confidence
   - Enforces "know WHAT before asking WHY"

3. **R/Y/G gate control** (structural pathways):
   - Red: node/axis blocked (not ready)
   - Yellow: preparing/conditional (L1 established, L2 opening)
   - Green: ready/fire (attend now)
   - These gates drive the internal executive signal chain through brain compartments

4. **contributes_to graph biasing**:
   - Cross-domain links are taxonomy facts (Acoustics → Phoneme Primitives)
   - Explicit bias, not learned

5. **attn_tensors per node** (pre-computed domain membership):
   - Each node's 7-dim axis weights define which axes it belongs to
   - Not learned — from `main/build/attn_tensors.json`

### What needs fixing

The current TaxonomyGPT uses **generic learned cross-attention** — every forward pass attends to all 435 nodes without constraint. This violates taxonomy ground truth.

**Correct architecture should:**
- Query → detect active attributes → filter to sparse candidate nodes
- Cross-attention masked/biased by:
  - Attribute matching (only nodes with query's active attributes)
  - R/Y/G gate state (which axes are ready/preparing/blocked)
  - contributes_to graph (explicit cross-domain bridges)
  - Pre-computed attn_tensors (not learned axis membership)

This enforces the hierarchy during thought generation: multi-modal senses fire in sequence (L1 grounding → L2 reasoning), creating structured reasoning chains that can't hallucinate outside taxonomy constraints.

### Integration with existing spec

The README describes:
- `morph_os_attn_hooks` (HR-01 to HR-07 injection points)
- 6W1H recursive deepening (L1 → L2 → L3...)
- `omega_signal_bus` (inter-compartment routing with R/Y/G transforms)
- `contributes_to` as cross-head interconnection map

These were described as **attention bias mechanisms for routing**, but they're actually **constraints for generative reasoning**. The generative model must respect these structures during text generation, not just during node classification.

### Next steps

1. **Implement attribute-gated sparse attention** - filter node_hvs per batch based on detected attributes
2. **Add 6W1H sequencing** - separate L1/L2 attention heads with dependency gating
3. **Integrate R/Y/G gates** - control which nodes/axes can be attended at each generation step
4. **Load pre-computed attn_tensors** - bias cross-attention using taxonomy facts, not learned weights
5. **Add contributes_to graph** - explicit edge biasing in cross-attention scores

Without these constraints, the model is just a generic GPT with taxonomy as external memory. With them, it becomes a **taxonomy-grounded reasoning engine** that can't violate physical/domain truths.

---

## What to read next

- **`uni_router_taxonomy_read_log.md`** (this directory) — full timestamped inspection log across 9 passes,
  2026-04-23 through 2026-04-24. The 12:38 pass is critical: it corrects the prior audit.
  The 19:16 pass documents `gguf_to_scratchpad.py` pre-rewrite audit.
- **`docs/preamble/cot-auditability-morphological-curriculum.md`** — CoT, auditability, and curriculum design decisions.
- **`main/src/compiler/schema_compiler.py`** — how the taxonomy is compiled to build artifacts.
- **`main/build/node_table.json`** — the flat compiled record used at runtime.
- **`tools/3d_generation/Geometric_manifestation/omega_signal_bus_v001.json`** — standalone earlier signal bus
  spec; confirms bus design stability.
- **`tools/3d_generation/Geometric_manifestation/wormega.md`** — full worm/omega philosophy and visual lock theory.

---

## `master_regex.json` is a duplicate of `linguistic_layers` — DO NOT use the copy

**Confirmed: 2026-04-27**

`meta_learn/src/config/master_regex.json` (17 keys) is an **exact copy** of `uni_router_taxonomy.json → linguistic_layers` (also 17 keys, identical subkeys and patterns). They are byte-for-byte equivalent in structure.

**Canonical source:** `uni_router_taxonomy.json → linguistic_layers`  
**Stale copy to deprecate:** `meta_learn/src/config/master_regex.json`

Any module loading `master_regex.json` should instead load `linguistic_layers` from the taxonomy. The taxonomy is the single source of truth — `master_regex.json` will drift and already introduces ambiguity about which is authoritative.

### The 17 sections inside `linguistic_layers`

| Section key | What it covers |
|---|---|
| `level_1_graphology` | punctuation, delimiters, capitalization, shouting, proper_noun_hint |
| `level_2_morphology` | present_participle, past_tense, plural/3ps, adverbial_suffix, nominal_suffix, comparative/superlative |
| `level_3_lexical` | pronouns, copula_verbs, modal_verbs, negation, articles, quantifiers |
| `level_4_syntax` | noun_phrase, verb_phrase, subordinate_clause, relative_clause, passive_voice |
| `level_5_semantics` | state_proposition, causal_proposition, agent_action, goal_pursuit |
| `level_6_pragmatics` | greetings, farewells, questions, assertions, commands, apologies |
| `level_7_discourse` | sequential, transitions, summary_markers, elaboration |
| `domain_academic` | lexical_scholarly, formal_assertions, citation_markers, statistics_methodology, biology, chemistry |
| `domain_physics` | mechanics, thermodynamics, electromagnetism, quantum |
| `domain_technical` | hardware_software |
| `domain_intents` | informative, directive, expressive, commissive |
| `domain_informal` | contractions, slang |
| `domain_idiomatic` | composite |
| `domain_meta` | learning_process |
| `entities_temporal` | time, date, relative |
| `entities_numerical` | currency, percentage, measurements |
| `entities_properties` | material, weight, dimensions |

---

## 6W1H axis structure — where it lives in the taxonomy

**Two locations:**

1. **`6w1h_dependency_graph`** (top-level key) — the dependency DAG:
   - L1 (no deps): `WHAT`, `WHERE`, `WHEN`  
   - L2 (depend on L1): `WHY` → (WHAT, WHERE) · `WHO` → (WHERE) · `HOW` → (WHAT, WHEN) · `WHICH` → (WHAT, WHERE)

2. **`morph_defaults.6w1h_dependency_order`** on every node — canonical axis order:  
   `['WHAT', 'WHERE', 'WHEN', 'WHY', 'WHO', 'HOW', 'WHICH']`

**Axis signal words** (e.g. `WHAT → ['is', 'are', 'means', 'refers', ...]`) do NOT have a dedicated config key. They are hardcoded approximations in `level1_resolver.py._AXIS_SIGNALS`. These should be extracted into `meta_learn/src/config/default/6w1h_signals.json` and loaded from there.

---

## `uni_router_state.json` — confirmed location and purpose

**Location:** `meta_learn/src/config/default/uni_router_state.json` (1.1MB)  
**Schema:** `3.0-design-b-state`  
**Split date:** `2026-04-04`  
**Top-level keys:** `schema_version`, `taxonomy_hash`, `taxonomy_version`, `split_date`, `last_session_id`, `last_updated`, `total_nodes_with_state`, `nodes`

This is the runtime traversal state for all 435 taxonomy nodes. It is generated from the taxonomy — not hand-authored. `Level2Associator` was designed to load this file for warm-starting association graphs. Its stale `gpt_tax/` path simply needs updating to point here.

---

## How to load the regex patterns in code

```python
import json
from pathlib import Path

_TAXONOMY = Path(__file__).resolve().parents[N] / 'config' / 'default' / 'uni_router_taxonomy.json'

with open(_TAXONOMY) as f:
    _tax = json.load(f)

LINGUISTIC_LAYERS = _tax['linguistic_layers']

# Example: get L2 morphology patterns
l2 = LINGUISTIC_LAYERS['level_2_morphology']
# l2 = {'present_participle': '\\w+ing\\b', 'past_tense': '\\w+ed\\b', ...}
```

Do NOT load `master_regex.json` as a standalone file. It is a snapshot copy and will diverge.

