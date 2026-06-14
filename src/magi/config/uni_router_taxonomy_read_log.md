# uni_router_taxonomy.json read log

The first sections of this note were based only on the earlier inspection I had already performed, without re-reading the JSON while writing. A later section records a fresh pass and explicitly calls out newly observed details.

## 2026-04-23T05:07:23.657+12:00

I first inspected `/home/commander/Desktop/sandbox/uni_router_taxonomy.json`.

What I established from that read:

- File size was about 2.0 MB.
- The top-level JSON value was a `dict` / object.
- The top-level keys included:
  - `schema`
  - `metadata`
  - `foundations`
  - `physical_sciences`
  - `life_sciences`
  - `medical_and_health_sciences`
  - `human_sciences`
  - `formal_sciences`
  - `applied_sciences`
  - `arts_and_humanities`
  - `interdisciplinary_fields`
  - `quests`
  - `unknowns`
  - `generations`
  - `meta`
  - `compartment_atlas`
  - `worm_lineage`
  - `anatomical_to_omega_map`
  - `6w1h_dependency_graph`
  - `temporal_verb_allowed_set`
  - plus more system-specific sections after those

My interpretation at that point:

- This did not look like ordinary application state or a simple data export.
- It looked like a large ontology / taxonomy / routing schema.
- The structure mixed academic knowledge domains with system-behavior sections, which suggested it was meant to support inference, classification, or tool/agent orchestration.

## 2026-04-23T05:09:35.022+12:00

From the same earlier inspection, I had already identified more specific structure:

- `schema` was a descriptive object.
- `metadata` summarized counts and shape.
- Major domain trees existed for sciences, humanities, applied sciences, and interdisciplinary areas.
- There were also unusual framework-oriented sections such as:
  - `tool_axiom`
  - `omega_signal_bus`
  - `agent_manifest`
  - `morph_bridge`
  - `morph_os_attn_hooks`
  - `morph_os_native_functions`
  - `morph_os_rgy_ptsd`
  - `linguistic_layers`
  - `taxonomy_reference`
  - `variant_schema`
  - `biosphere_schema`
  - `english_hierarchy`

My interpretation at that point:

- The file appeared to join at least two things into one artifact:
  1. a universal knowledge taxonomy
  2. a system architecture model for agents, tools, signals, language layers, and inference flow
- Because those were blended together, I thought of it as a "master schema" rather than just a taxonomy.

## 2026-04-23T05:10:41.688+12:00

From the values I had already extracted earlier, I knew these descriptive facts:

- `schema.name`: `Universal Knowledge Attribute Potential Matrix`
- `schema.description`: `L0+L1 taxonomy only. Instance state (L2) and audit (L3) are in uni_router_state.json.`
- `schema.purpose`: it provides a foundational attribute space from which variants can compose instance variable profiles based on type, environment, encounter, and association intersections
- `schema.version`: `3.1-taxonomy`
- `schema.variant`: `design_b_clean_separation`
- `schema.generated`: `2026-03-06T22:45:00Z`
- `schema.author`: `System Architecture Integration`
- `schema.source_design`: `uni_router_v3_design_proposal.md`
- `schema.split_from`: `3.0-design-b`
- `schema.split_date`: `2026-04-04T08:11:18.780201+00:00`

- `metadata.total_nodes`: `435`
- `metadata.total_attributes`: `1247`
- `metadata.max_depth`: `5`
- `metadata.interdisciplinary_links`: `342`
- `metadata.temporal_layers`: `past`, `present`, `future`, `potential`
- `metadata.uncertainty_zones`: `known_unknowns`, `unknown_unknowns`, `blind_spots`

My interpretation at that point:

- The file explicitly presents itself as a foundational taxonomy layer, not a runtime state file.
- The wording around L0, L1, L2, and L3 suggests a layered architecture:
  - taxonomy
  - instance state
  - audit / trace or similar record-keeping
- The counts and cross-links imply a designed conceptual system, not a casual hand-written notes file.

## 2026-04-23T05:11:01.785+12:00

What I think so far, without adding new reads:

- `uni_router_taxonomy.json` appears to be a generated reference artifact for a broader system.
- Its role seems to be to define the conceptual space that another file or runtime can use.
- The plain-language domains make it look like a universal knowledge map.
- The engineering-oriented domains make it look like a reasoning / routing / agent framework.
- The most likely high-level description is:

> A master ontology and attribute taxonomy used to organize knowledge domains and to support inference, routing, tooling, or agent behavior in a larger architecture.

## 2026-04-23T05:12:04.008+12:00

Fresh pass: new details I had not written down before.

### Newly observed overall structure

- The file has `37` top-level keys, not just the first batch I initially listed.
- Additional top-level sections I had not explicitly logged before included:
  - `lint_config`
  - `academia`
  - `system_signals`
  - `morph_os_attn_hooks`
  - `morph_os_native_functions`
  - `morph_os_rgy_ptsd`
- This strengthens the impression that the file is trying to be both a knowledge taxonomy and an operating schema for an agent/system runtime.

### Newly observed `tool_axiom` details

- `tool_axiom.tools` contains `23` tool entries.
- `tool_axiom.domain_index` contains `12` domain entries.
- `tool_axiom.signal_bus_tool_map` contains `14` entries.
- A sample of tool ids includes:
  - `001` through `012`
  - `_note_013_015`
  - `013`
  - `014`
- This looks less like a normal API catalog and more like a numbered canonical tool registry tied into the rest of the taxonomy.

### Newly observed `bash_6w1h_index` details

- `bash_6w1h_index.sections` contains `13` major sections:
  - `fs_operations`
  - `text_processing`
  - `process_control`
  - `network_io`
  - `package_management`
  - `system_monitoring`
  - `security_audit`
  - `compression_archives`
  - `scripting_constructs`
  - `systemd_integration`
  - `container_ops`
  - `git_integration`
  - `automation_utilities`
- The first section I inspected, `fs_operations`, is extremely detailed. It includes:
  - categories
  - utility ids such as `fs_b001`
  - natural-language descriptions
  - `6w1h` metadata (`what`, `where`, `when`, `why`, `who`, `how`, `which`)
  - examples
  - Python equivalents
  - dependency notes
  - policy defaults / overrides
- This means the file is not only describing knowledge domains; it is also encoding executable-tool semantics in a very structured way.

### Newly observed `6w1h_dependency_graph` details

- The dependency graph has `7` nodes.
- The first node is:
  - `id`: `WHAT`
  - `level`: `1`
  - `depends_on`: `[]`
- That suggests the 6W1H model is represented as a formal dependency structure, not just an explanatory label set.

### Newly observed `compartment_atlas` details

- `compartment_atlas` has `10` named compartments.
- These are not abstract placeholders only; they tie geometry, state space, and anatomical regions together.
- Examples:
  - `omega_0` = **Primal Doubt**, with anatomical primary `Periaqueductal Gray (PAG)`
  - `omega_2` = **Logger**, with anatomical primary `Hippocampus`
  - `omega_3` = **Conflict Detector**, with anatomical primary `Amygdala`
  - `alpha_inf` = **Possibility Generator**, with anatomical primary `Lateral Prefrontal Cortex`
  - `alpha_1` = **Selector**, with anatomical primary `Basal Ganglia`
  - `alpha_0` = **Decider (The Actor)**, with anatomical primary `Supplementary Motor Area`
  - `dmn` = **Default Mode Network**
  - `salience_network` = **Gate**
  - `motor_output` = **Execution**
  - `pineal` = **Temporal Eye**
- Several entries use mathematical or topological metaphors such as:
  - Euclidean point
  - Klein bottle
  - Hyperbolic manifold
  - elliptic return
- This is much more specific and idiosyncratic than a normal taxonomy. It behaves like a theory of cognition encoded as schema.

### Newly observed `worm_lineage` details

- The file contains an evolutionary narrative:
  - root: `600mya bilaterian (302 neurons, 1 light-sensitive spot)`
  - chained milestones from primitive light detection through basal ganglia, hippocampus, amygdala/ACC, motor output, DMN, and LPFC
- It also contains a strong interpretive claim:
  - "The worm still runs inside."
  - PTSD is described as reversion to an "ur-worm state"
- This confirms the file is not purely technical. It embeds a speculative explanatory worldview.

### Newly observed anatomical mapping details

- `anatomical_to_omega_map` has `15` entries.
- Sample mappings:
  - `Cerebrum.Basal Ganglia` -> `alpha_1`
  - `Cerebrum.Frontal Lobe` -> `alpha_0`
  - `Cerebrum.Parietal Lobe` -> `dmn`
  - `Cerebrum.Temporal Lobe` -> `omega_2`
  - `Cerebrum.Occipital Lobe` -> `alpha_inf`
  - `Cerebrum.Corpus Callosum` -> `salience_network`
  - `Cerebellum.Cerebellar Cortex` -> `motor_output`
  - `Brainstem.Midbrain` -> `omega_0`
- This is another sign the file is trying to bridge anatomy, cognition, and abstract system roles.

### Newly observed `omega_signal_bus` details

- This section is highly concrete:
  - `bus_protocol_version`: `1.0`
  - `clock_rate_hz`: `40`
- It defines explicit signal types such as:
  - `tensor_flow`
  - `attribution_tag`
  - `conflict_flag`
  - `doubt_coefficient`
  - `salience_gate`
  - `superposition_vector`
  - `narrative_chunk`
  - `error_signal`
  - `motor_command`
  - `self_reference_loop`
- It also defines inference-cycle states:
  - idle
  - input detection
  - possibility generation
  - selection
  - action
  - feedback integration
  - error recovery
  - self reference
- The routing table is detailed enough to specify transforms between named compartments.
- Failure handlers include:
  - `cascade_detected`
  - `log_corruption`
  - `selection_paralysis`
  - `narrative_dissociation`
  - `klein_bottleneck`
- This is one of the clearest pieces of evidence that the file is trying to model an inference engine, not just store taxonomy labels.

### Newly observed language / schema details

- `taxonomy_reference` organizes language analysis into:
  - core hierarchy
  - extension domains
  - extraction entities
  - contextual layers
- `english_hierarchy` explicitly defines a 7-level ladder:
  - phonology/graphology
  - morphology
  - lexical
  - syntax
  - semantics
  - pragmatics
  - discourse
- `english_hierarchy.inference_flow` is:
  - `Bottom-up (Feature Extraction) to Top-down (Contextual Understanding)`
- `variant_schema` is extensive and includes:
  - `entity_core`
  - `attribution_space`
  - `taxonomy_layers`
  - `metaphysical_classification`
  - `complexity_hierarchy`
  - `activation_triggers`
  - `evolution_rules`
  - `spatial_embedding`
  - `relationship_map`
  - `memory_palace`
  - `validation_rules`
  - `dependency_graph`
- Notably, `validation_rules` includes:
  - primary dimensions must have weights
  - dependency graph must be acyclic
  - confidence score must remain within 0 to 1

### Newly observed embedding / tokenization details

- `parsed_embeddings.tokens` is structured into:
  - `unigrams`
  - `bigrams`
  - `trigrams`
- Counts I extracted:
  - `1000` unigrams
  - `500` bigrams
  - `250` trigrams
- The embeddings block is not a vector matrix. It is a dict of scalar weights:
  - `technical`
  - `data`
  - `web`
  - `system`
  - `time`
- So the "embedding" concept here appears lightweight and symbolic, not a conventional ML embedding store.

### Newly observed agent/system-specific details

- `agent_manifest.oral_verb_space` is an empty object.
- `agent_manifest.minimum_inference_vector` includes:
  - confidence threshold
  - activation energy
  - required / optional signals
  - signal weights
  - temporal thresholds
  - spatial thresholds
- `agent_manifest.temporal_account` includes lifecycle-style metadata such as decay and seasonality.
- `agent_manifest.spatial_embedding` includes 3D-style fields such as bounding box, volume, and center of mass.
- `system_signals` splits into:
  - `hardware`
  - `environment`
- `morph_os_native_functions` includes:
  - `6w1h_instantiation`
  - `native_functions_per_domain`
  - `command_chain`
- `morph_os_rgy_ptsd` includes:
  - `rgy_loops`
  - `user_trust_grading`
  - `bash_function_mapping`
  - `agnostic_tool_axiom`
  - `minimal_deterministic_fetching`
  - `event_utility_tracking`
  - `prototype_sequence`
- `academia.synergetic_hooks` contains prewritten conversational prompts such as:
  - "Shall we analyze this evidence together?"
  - "I detect a methodological gap here. How should we validate this?"

### Updated interpretation after the fresh pass

- This file is more than a taxonomy.
- It combines:
  1. a universal knowledge classification tree
  2. a linguistic analysis model
  3. a cognition-inspired compartment model
  4. a signal-routing / inference-cycle design
  5. a structured tool and bash utility ontology
  6. an agent/runtime metadata layer
- So my updated description is:

> `uni_router_taxonomy.json` is a hybrid ontology artifact: part knowledge taxonomy, part language-analysis schema, part cognition metaphor, and part agent/tool runtime design document encoded as JSON.

## 2026-04-23T05:15:16.633+12:00

Deeper pass: more specific findings after looking at the smaller and more repetitive sections.

### Repeated template-node pattern

- `quests`, `unknowns`, `generations`, and `meta` are not just loose categories.
- Each child entry I sampled uses the same repeated 12-field node schema:
  - `node_id`
  - `name`
  - `description`
  - `attribute_potentials`
  - `inherits_from`
  - `flag`
  - `brain_compartment`
  - `gap_threshold`
  - `gate_default`
  - `oral_verb_map`
  - `morph_defaults`
  - `contributes_to`
- This means the file is highly templated. These sections are designed as operational node types, not only descriptive labels.

### The repeated node template includes decision/gating behavior

- The sampled nodes (`quests.active`, `unknowns.known_unknowns`, `generations.past`, `meta.taxonomy`) all shared:
  - `flag: GAI`
  - `brain_compartment: salience_network`
  - `gap_threshold: 0.4`
  - `gate_default: Y`
- Their `oral_verb_map` has three interpretive stages:
  - `PRIMITIVE`
  - `INFERRED`
  - `OBSERVED`
- Each stage has three states:
  - `gap`
  - `unknown`
  - `full`
- Their `morph_defaults` also repeat a decision policy:
  - attention tensor default of `[0.25, 0.25, 0.25, 0.25]`
  - a built-in native `detect` function anchored to `_text_to_signal`
  - gate logic for `G`, `Y`, and `R`
  - a fixed `6w1h_dependency_order`
- This makes the file look even more like a runtime policy system. Nodes are not passive taxonomy entries; they carry confidence thresholds, routing defaults, and action rules.

### RYG gating is central

- The gate logic I saw was explicit:
  - `G`: confidence >= 0.70 and ptsd_weight < 0.30
  - `Y`: confidence >= 0.50 and ptsd_weight in [0.30, 0.70)
  - `R`: confidence < 0.50 or ptsd_weight >= 0.70
- That same red/yellow/green framing appears elsewhere in `morph_os_rgy_ptsd`.
- So the file is not only classifying information; it is classifying confidence/trust state and deciding how much autonomy to allow.

### PTSD / trust weighting is not incidental

- `morph_os_rgy_ptsd` is not a throwaway name.
- It contains:
  - `rgy_loops`
  - `user_trust_grading`
  - `bash_function_mapping`
  - `agnostic_tool_axiom`
  - `minimal_deterministic_fetching`
  - `event_utility_tracking`
  - `prototype_sequence`
- The sampled node gate logic directly references `ptsd_weight`.
- This suggests the schema explicitly models system behavior as a function of trust, uncertainty, and failure sensitivity.

### There is a concrete imagined deployment layout

- `morph_os_rgy_ptsd.prototype_sequence` reads like an install/bootstrap plan.
- It references specific filesystem targets such as:
  - `/usr/local/bin/colony/`
  - `/var/gpt/colony/axioms/templates/`
  - `/var/gpt/colony/axioms/active/`
  - `/var/gpt/colony/gates/rgy_config.json`
  - `/var/gpt/colony/index/key_resolver.sh`
  - `/var/gpt/colony/users/`
- It includes step-by-step actions such as:
  - initialize bash functions
  - load tool axioms
  - set RGY loops
  - establish key resolution
  - grade user trust
  - test 6W1H chain
  - iterate based on results
- This is strong evidence that the file is acting partly as a conceptual operating manual for a proposed system called or imagined as a `colony`.

### `bash_6w1h_index` is more than documentation

- Earlier I noted it was detailed; the new finding is that it behaves like a crosswalk:
  - shell command
  - policy defaults
  - 6W1H classification
  - examples
  - Python equivalence
  - dependency metadata
- In other words, it tries to normalize shell tooling into the same ontology as cognition, taxonomy, and runtime routing.

### `tool_axiom` reveals execution tiers

- `tool_axiom` separates tools into:
  - `standalone_subset`
  - `standalone_when_local`
  - `requires_external`
  - `pixel_pipeline_tools`
- It even defines a pipeline string:
  - `017→018→019→016→020→021`
- So tools are not just enumerated; they are grouped by execution context and chained into workflows.

### `morph_os_attn_hooks` is highly specific

- This section contains concrete hook points such as:
  - `00_FOUNDATIONS.00_METAPHYSICS`
  - `01_PHYSICAL_SCIENCES.00_PHYSICS.02_ELECTROMAGNETISM`
  - `02_LIFE_SCIENCES.01_ECOLOGY.13_ELECTROSTATIC_ECOLOGY`
  - `04_FORMAL_SCIENCES.02_COMPUTER_SCIENCE.11_ARTIFICIAL_INTELLIGENCE`
  - `06_PHILOSOPHY_AND_ETHICS.00_ETHICS.07_CREATION_ETHICS`
  - `08_INTERDISCIPLINARY_FIELDS.10_PHENOMENOLOGY.03_MAGIC_EXPLAINED`
- Each hook point carries:
  - an attention tensor
  - hash references
  - a storage path
  - a storage type such as `meta`, `domain`, `taxa`, or `interdisciplinary`
- This suggests the file is designed to drive selective context loading or context weighting.

### GPT-specific cross-inference appears explicitly

- `morph_os_attn_hooks.gpt_cross_inference` explicitly names:
  - `gpt4_attn_encoder`
  - `gpt4o_context_router`
- It contains a `cross_inference_map` made of paired hashes, weights, and storage paths.
- That is one of the clearest signs that the file is partly a speculative architecture for multi-model coordination, not just a static taxonomy.

### `biosphere_schema` points to another separate protocol

- `biosphere_schema` is a compact contract document inside the larger JSON.
- Its title is `biosphere_sync_schema`.
- Its description says it is a:
  - cross-environment nest sync contract
  - field nest (Level 2) -> home nest (Level 1)
  - generated on USB return
  - read by `HomeColony.integrate_field_report()`
- This introduces another framing:
  - colony / nest metaphor
  - field-to-home synchronization
  - explicit ingestion contract
- So the taxonomy file is also storing embedded integration specs for other subsystems.

### Some parts are stubs or placeholders

- `lint_config` is only:
  - `_comment`: stub, with rule set elsewhere
  - `_populated`: `False`
- `agent_manifest.oral_verb_space` is an empty object.
- That implies the file is partly complete and partly scaffolding for future fill-in.

### Updated interpretation after this deeper pass

- The file is not only a data artifact and not only a design note.
- It behaves like a **compressed architecture bundle**:
  1. ontology
  2. runtime policy
  3. trust/gating model
  4. tool registry
  5. context-routing map
  6. speculative deployment blueprint
- The strongest new insight is that many entries are **operational templates** with thresholds, routing, hooks, and bootstrap steps, not just taxonomy labels.

## 2026-04-23T05:17:09.872+12:00

Another pass: structural fingerprints, drift, and outliers.

### The 435-node claim checks out exactly

- I counted `435` objects with `node_id` fields during recursive traversal.
- That matches `metadata.total_nodes = 435`.
- So the metadata is not decorative; at least this count is internally consistent.

### The schema is extremely repetitive by design

- Recursive key-frequency profiling showed the same operational fields repeated across most nodes.
- High-frequency keys included:
  - `type`, `base`, `range`
  - `gap`, `unknown`, `full`
  - `deterministic`, `probabilistic`, `morphological`
  - `node_id`, `attribute_potentials`, `contributes_to`
  - `brain_compartment`, `gap_threshold`, `gate_default`
  - `oral_verb_map`, `morph_defaults`, `gate_logic`
- This strongly suggests the file was generated from a schema template rather than authored node-by-node manually.

### Most nodes default to yellow-gated salience handling

- Gate defaults:
  - `Y`: `434`
  - missing / none: `1`
- Brain-compartment distribution from recursive scan:
  - `salience_network`: `141`
  - `omega_2`: `112`
  - `alpha_inf`: `97`
  - `alpha_0`: `55`
  - `omega_3`: `17`
  - `dmn`: `12`
  - empty string: `1`
- This indicates the file is not evenly distributed across its cognitive compartments.
- It is heavily biased toward salience, logging, and possibility-generation roles.

### Flag distribution is uneven and informative

- Flag counts from the recursive pass:
  - `GAI`: `126`
  - `BIO`: `69`
  - `APP`: `55`
  - `PHY`: `54`
  - `MED`: `43`
  - `FRM`: `33`
  - `MET`: `17`
  - `INT`: `15`
  - `HUM`: `12`
  - `CHE`: `11`
- This suggests the file is dominated by general/agentic and science-oriented tagging, with humanities less densely represented by flag count.

### There is naming drift between sections

- The top-level taxonomy uses:
  - `arts_and_humanities`
  - `life_sciences`
- But some runtime hook paths refer to:
  - `06_PHILOSOPHY_AND_ETHICS`
  - `02_LIFE_SCIENCES.03_ZOOLOGY`
- These are not wrong in a broad sense, but they show different naming regimes living in the same file.
- Example:
  - top-level philosophy lives under `arts_and_humanities.philosophy`
  - but a hook path refers to `PHILOSOPHY_AND_ETHICS`
- That looks like schema drift or partial carryover from an earlier taxonomy naming scheme.

### The tokenized embedding text appears stale

- `schema.version` is explicitly `3.1-taxonomy`.
- But the leading parsed unigrams begin with tokens equivalent to:
  - `schema version 2 0 ...`
- That implies the `parsed_embeddings.tokens` content may have been generated from an earlier draft or earlier schema text and then left behind.
- This is one of the clearest internal inconsistencies I have seen so far.

### The major domain trees are not all shaped the same way

- `foundations` entries look more like direct attribute nodes.
- Most big disciplines like `physics`, `biology`, `medicine`, `anthropology`, `mathematics`, `engineering`, and `philosophy` include a `subdomains` tree.
- So there are at least two broad structural styles:
  1. direct node records
  2. branch nodes with nested `subdomains`
- Example subdomain patterns I confirmed:
  - `life_sciences.ecology` contains `13_electrostatic_ecology`
  - `interdisciplinary_fields.phenomenology` contains `03_magic_explained`
  - `arts_and_humanities.philosophy` contains `02_ethics`

### Some unusual topics are fully embedded in the taxonomy, not side notes

- `electrostatic_ecology` is a real named subdomain under ecology.
- `magic_explained` is a real named subdomain under phenomenology.
- This is important because it shows the file is not strictly conservative or mainstream in how it partitions knowledge.
- It explicitly bakes in unusual or synthetic categories at the same level as more standard academic ones.

### I found one concrete structural outlier

- Only one node was missing `inherits_from` in the recursive scan:
  - `formal_sciences.logic` (`node_id: 05.04`)
- That same node also has:
  - an empty `brain_compartment`
  - no `gap_threshold`
  - no `gate_default`
  - no `oral_verb_map`
  - no `morph_defaults`
- So `Logic` appears structurally incomplete compared with the rest of the taxonomy.
- This could be intentional, but it looks more like a partially migrated or partially generated node.

### Updated interpretation after this pass

- The file is not just dense; it is **layered, templated, and slightly drifted**.
- Some parts are rigorously generated and internally consistent.
- Other parts show signs of:
  - stale embedded artifacts
  - naming-regime overlap
  - partial migration
  - isolated incomplete nodes
- That makes it feel like a living design artifact that has been revised across versions rather than a single cleanly regenerated release.

## 2026-04-23T05:26:19.065+12:00

Interpretive notes before inspecting any additional provisions in `Archive`.

### What this could become

- My current view is that this JSON could evolve into a **unified ontology plus control-plane** for a reasoning system.
- The strongest future shapes I identified were:
  - a runtime context router
  - an agent operating system
  - a knowledge compiler
  - a multi-model orchestration layer
  - a research memory system
  - a human-machine reasoning interface
- The common thread is that the taxonomy is not only about naming knowledge; it is already leaning toward routing, gating, memory, and action policy.

### The likely computational core

- I think the smallest viable executable form is a **policy-driven state machine loop**.
- A plausible loop shape is:

`input -> classify -> route -> evaluate confidence/risk -> choose action -> execute -> observe result -> update state`

- More specifically for this file, I think the loop would revolve around **attribution-gap resolution**:

`signal/input -> n-gram + feature decomposition -> situational bias/context injection -> tentative slotting -> gap check -> resolve/re-route -> confidence/gate decision -> action or defer`

- That means the JSON is not just a store of categories; it looks like a candidate vocabulary for:
  - decomposition
  - slotting
  - gap detection
  - contextual biasing
  - repair / re-routing
  - gated action

### What brings it from JSON artifact to working system

- A state machine alone is not enough unless the JSON becomes executable through additional layers.
- The major transition path I identified is:

`JSON -> validated schema -> compiled indexes -> runtime policies -> real adapters -> measurable behavior`

- Concretely, that implies:
  - a strict schema and compiler
  - a runtime that actually consumes the compartments, gates, and tool axioms
  - adapters from real inputs and tools into taxonomy nodes and signals
  - persistent state and memory
  - implemented decision policies
  - evaluation loops
  - interfaces for inspection and editing

### Why cleanup and linting matter

- The file now appears rich enough that manual maintenance will not scale.
- Because I observed:
  - stale tokenized text
  - naming drift
  - at least one structurally incomplete node
  - mixed template styles
- I think the file needs both:
  1. a **cleaner / normalizer**
  2. a **linter / compiler**
- The cleaner would normalize aliases, naming, derived fields, and regenerated sections.
- The linter/compiler would reject broken references, incomplete nodes, and stale derived artifacts, then emit compiled lookup structures.

### Current synthesis

- My strongest present interpretation is:

> This file looks like an early source artifact for a gap-driven contextual attribution engine: a system that decomposes inputs, slots them into a taxonomy under situational bias, resolves attribution gaps through routing and policy, and only then commits to action.

- If that is right, the JSON is not the system itself.
- It is closer to the **conceptual source code** for the system.

## Limits of this note

- This is not a complete explanation of every section.
- The earlier sections intentionally avoided a new pass over the JSON.
- The later section reflects a fresh inspection and adds newly observed details.
- Any uncertainty now is about intended meaning, not about whether these structures exist in the file.

---

## 2026-04-24T09:27:31+12:00 — Anchored HD Axis Design Preamble

**Context:** Architectural discussion about how 6w1h attribution should work as HD dimensional routing.

**The problem with random axis HVs:**

Standard HD computing uses randomly generated orthogonal vectors as role/axis HVs. Orthogonality holds statistically at D=10000. The issue is that a random axis carries no semantic content — it is a blank coordinate. When you `bind(query_hv, what_axis_hv)` with a random `what_axis_hv`, the binding is geometrically valid but the axis itself doesn't know anything about what "what" means in the context of this taxonomy.

The user's instinct: *"logical anchor bias would be smarter and even outright more natural, it shouldn't dive through channels where gravity isn't possible as a hierarchical attribution."*

This is correct. Random axes don't respect the gravitational structure of the hierarchy. They can project through regions of the HD space that have no relationship to the query dimension being probed.

**The anchored axis approach:**

Derive each 6w1h axis HV from the taxonomy itself:

```
what_axis_hv  = hd_bundle( node_hvs[n] for all n where what-attribution is dominant )
how_axis_hv   = hd_bundle( node_hvs[n] for all n where how-attribution is dominant  )
why_axis_hv   = hd_bundle( node_hvs[n] for all n where why-attribution is dominant  )
where_axis_hv = hd_bundle( node_hvs[n] for all n where where-attribution is dominant )
when_axis_hv  = hd_bundle( node_hvs[n] for all n where when-attribution is dominant  )
who_axis_hv   = hd_bundle( node_hvs[n] for all n where who-attribution is dominant   )
which_axis_hv = hd_bundle( node_hvs[n] for all n where which-attribution is dominant )
```

Each axis HV is a superposition of the actual nodes that carry that attribution. The vector is not random — it is the geometric centroid of a whole region of the taxonomy. Binding a query against `what_axis_hv` amplifies cosine similarity with entity/concept nodes and suppresses similarity with process/method nodes — because those are the actual distributions in the space.

**Why hierarchy gravity is preserved:**

Node HVs are prefix-compositional. `04.04.02` (Morphology) is geometrically close to `04.04` (Linguistics) because they share the same HV prefix construction chain. If `04.04` has dominant `what` attribution, then `04.04.01`, `04.04.02`, and `04.04.03` are already close in HD space — they inherit that gravity without needing to be explicitly listed in the bundle.

Random axes break this: they project query vectors into an arbitrary direction that has no relationship to the prefix structure. You can end up scoring `04.04.02` and `07.02.01` equally because they happen to have similar projections onto a meaningless random axis.

**Orthogonality is still guaranteed:**

The anchored axes are near-orthogonal because the node clusters that define them are on genuinely different sides of the HD space. "What" nodes (entities, definitions, concepts) and "How" nodes (procedures, algorithms, methods) occupy different regions — their bundles will be approximately orthogonal. No randomness needed; the geometry already separates them.

**What this means for implementation (future phase):**

This is not a change to the current code. The current channel slicing (`precompute_node_channels()`) is a simpler approximation — it slices the D=10000 vector into 7 equal sub-vectors and treats each as a channel. That is correct in structure (same 7-fold axis idea) but uses fixed position slices rather than semantically-anchored projections.

The anchored approach would replace or augment this:
1. Build `axis_hvs.pt` — 7 vectors derived from node_hvs via `hd_bundle()` on weighted node subsets
2. At routing: for each axis `a`, compute `q_a = bind(query_hv, axis_hvs[a])`, score against all nodes
3. Final score = weighted combination of per-axis scores using `attn_w[node, 7]`

Assets already available: `node_hvs.pt` (exists), `attn_tensors.json` (gives per-node weights per axis channel), `hd_substrate.py` (`hd_bundle` already implemented).

**Why this was deferred:**

The prefix-compositional geometry already gives the routing most of what it needs for current scale (435 nodes). The anchored axis approach becomes critical when: (a) routing needs to decompose ambiguous multi-axis queries, (b) story generation requires walking specific attribution dimensions, or (c) the vocabulary grows large enough that channel slicing loses precision. None of those conditions are met yet. English game curriculum (Phase 14) must build routing signal first.

**Decision recorded:** Anchored axis HVs are the correct architectural direction for full 6w1h HD routing. Random axes are rejected on the grounds that they violate the hierarchical gravity of the taxonomy.

---

## 2026-04-24T09:37:33+12:00 — Hierarchical Inheritance as Learning Game Proof Mechanism

**Context:** How the anchored HD axis design applies to the learning games, and what constitutes proof.

**The core argument against randomness:**

The taxonomy does not make assumptions about the relationships it encodes — it records what is already observable. Hierarchical gravity is measurable from any position in the tree. If `Mammal → produces_milk` is true, and `Cow is-a Mammal` is true, then `Cow → produces_milk` is not an inference risk — it is a consequence of position. The entity is *subject to* the system, not the originator of its attributes.

The only way this fails is if every observable phenomenon in the hierarchy is simultaneously hallucinated or misattributed. That is a much stronger epistemic bar than random axis projections, which carry no such grounding at all. This is why anchored axis design is not "an assumption" — it is grounded in a structure that was already verified before any model touches it.

**What this means for the learning game:**

A single learning session on a hierarchical chain is sufficient to enable reasoning about entities never explicitly trained on:

```
Session teaches:  Mammal → { produces_milk, warm_blooded, viviparous, ... }
Session teaches:  Cow is-a Mammal
Model infers:     Cow → produces_milk  (not memorised — inherited from position)

After N sessions:
Model observes:   milk production is not unique to Cow
                  it is a common structure the entity is SUBJECT TO
                  not an attribute that originated at Cow

Novel entity:     "A Beluga is a Mammal"
Model routes:     Beluga-queries → Mammal subtree → inherits attributes
                  without ever having seen Beluga in training
```

The game is teaching chains, not facts. Facts are consequences of chains.

**The G-gate reframe:**

Current G-gate: did the model route the query to the correct node?

Upgraded G-gate (once chains are learned):
- Did the model route a novel entity through its parent chain?
- Did it correctly inherit attributes it was never explicitly taught?
- Did it discriminate: is milk production a Mammal attribute or a Cow-specific attribute?

This is the proof. Not accuracy on known entities — generalisation to unknown entities via correct chain traversal.

**Common structure vs unique attribute:**

Seeing `Cow → milk`, `Whale → milk`, `Dog → milk` enough times shows:
- milk production is not a Cow attribute
- it is a Mammal system attribute that Cow participates in
- the entity is subject to the system's structure

This is exactly what HD bundling does geometrically: the milk-production concept ends up close to the Mammal node HV, not uniquely close to Cow. The model learns the system, not the instance.

**Why this is different from a transformer:**

A transformer trained on text would learn `Cow → milk` as a co-occurrence pattern. It would not necessarily know *why*, and it would not generalise cleanly to `Beluga → milk` if Beluga-milk is rare in text. The taxonomy forces the hierarchy — `Beluga is-a Mammal` gives you the chain regardless of surface frequency.

This was the original reason for starting from the JSON: no inherited architectural assumptions from prior systems. The HD space inherits the taxonomy's structure, not a language model's statistical habits.

**The only move forward:**

An architectural decision only earns implementation if it makes undeniable structural sense — not just theoretical promise. The hierarchical inheritance test above is the falsifiable version of this claim:

- Build the Mammal chain game (WHAT: definition, HOW: attribute list, WHY: evolutionary basis, 6w1h decomposition)
- Run ~5 sessions, accumulate gap pairs for Mammal + 3-4 known instances (Cow, Dog, Whale)
- Test cold: route `"A Beluga is a Mammal. Does it nurse its young?"` — morph has never seen Beluga
- If the model routes through `life_sciences → zoology → mammals` → G: the proof holds
- If it routes to a random node → R: chain not learned yet, not a failure of the architecture, just needs more passes

That test is the single peg from which everything else hangs. It is measurable, observable, and does not depend on any claim about the model's intelligence.

---

## 2026-04-24T10:25:52+12:00 — 7-Head Taxonomy-Gated Attention Architecture

**Context:** Decision on transformer architecture and export format for first model dump.

**The attn_tensor discovery:**

All 482 nodes in the taxonomy have `attn_tensor_default: [0.143, 0.143, 0.143, 0.143, 0.143, 0.143, 0.143]` — uniform 1/7. The compiler populated defaults but never derived real weights from `attribute_potentials`. This means the 7-channel scoring built so far is doing nothing useful — every channel contributes identically. This is the root of why the routing hasn't differentiated on 6w1h axes.

The fix is a compiler pass, not an architectural change. The information needed is already in the taxonomy — `attribute_potentials` per node contains the signal. Map potential types to 6w1h axes, normalize, write real weights.

**7 heads, not generic:**

The attention heads are assigned semantic identities matching the 6w1h axes:
- WHAT (entity/concept), WHERE (context), WHEN (temporal), WHY (causal),
  WHO (agent), HOW (process/method), WHICH (discriminant)

Each head learns patterns specific to its axis. At each generation step, the current taxonomy node's `attn_tensor[7]` gates the head contributions — the taxonomy tells the attention what to amplify, not a learned gating mechanism. This keeps the hierarchical structure as a hard prior on the attention, not a soft learned tendency.

**Export format decision: GGUF**

Rationale:
- Custom llama.cpp already has `morph-omega` architecture slotted in
- `export_base_to_gguf.py` already exists in cdals/tools/gguf
- Quantization (Q4_K_M etc) available without extra work
- Inference without PyTorch at runtime — the GGUF is the portable artifact
- Our Python generation loop handles dev inference; GGUF is the package milestone

**Training/inference separation:**

The generation loop (`generator.py`) is the dev runtime — train, test, iterate, all
in Python from raw weights. GGUF export is a snapshot at milestone boundaries.
These never interfere. You don't need to run the GGUF to train — the GGUF is the
thing you hand to someone else or run on different hardware.

**The ordered unblock:**

Compiler fix (real attn_tensor weights) → morph_attention.py → generator.py →
training harness → GGUF export → build_v002. Nothing downstream is meaningful
until the compiler fix produces non-uniform attn_tensors.json.

**Note on existing infrastructure:**

The cdals project already went through the GGUF export path for MorphAlpha-v3-768
(16-layer, 768-hidden, GQA, RoPE, 60k vocab). That was top-down — architecture
first, taxonomy as decoration. This build is bottom-up — taxonomy first, attention
layer derived from its structure. The GGUF export process is the same; the model
being exported is fundamentally different in how its weights are grounded.

---

## 2026-04-24T12:31:00+12:00 — Full Structural Audit (Session C29F)

Performed via explore agent deep-read across all 37 top-level keys. This pass was specifically aimed at answering: **what already exists for sensory/pixel/phoneme attribution, and what is missing before adding new nodes.**

---

### Top-Level Keys (37 total)

```
schema, metadata, foundations, physical_sciences, life_sciences,
medical_and_health_sciences, human_sciences, formal_sciences,
applied_sciences, arts_and_humanities, interdisciplinary_fields,
quests, unknowns, generations, meta, compartment_atlas, worm_lineage,
anatomical_to_omega_map, 6w1h_dependency_graph, temporal_verb_allowed_set,
lint_config, linguistic_layers, taxonomy_reference, variant_schema,
tool_axiom, bash_6w1h_index, morph_bridge, biosphere_schema,
parsed_embeddings, english_hierarchy, academia, omega_signal_bus,
system_signals, morph_os_attn_hooks, morph_os_native_functions,
morph_os_rgy_ptsd, agent_manifest
```

---

### Signal Bus Infrastructure ✅

`omega_signal_bus` defines 10 signal types at 40 Hz:

| Signal Type | Encoding | Dimensions | BW |
|---|---|---|---|
| tensor_flow | float32 | variable | 60% |
| attribution_tag | utf8_string | max 256B | 15% |
| superposition_vector | float32 | 512 | — |
| motor_command | float32 | 32 | — |
| conflict_flag | boolean_with_confidence | — | 10% (error) |
| doubt_coefficient | float32 | [0,1] | — |
| salience_gate | float32 | [0,1] | — |
| narrative_chunk | json_object | — | 10% |
| error_signal | float32_with_source_id | — | 10% |
| self_reference_loop | klein_bottle_topology | — | — |

**Latencies**: omega→alpha 12.5 ns, alpha→alpha 8.3 ns, DMN broadcast 25.0 ns, salience 4.2 ns

Bus is ready to carry pixel/audio vectors via `tensor_flow`. No specialized `pixel_vector` or `phoneme_vector` signal types defined yet.

---

### Compartment Atlas (9 compartments)

| Compartment | Anatomical Primary | Key Role | Relevance to Sensory |
|---|---|---|---|
| omega_0 | PAG (Periaqueductal Gray) | Primal doubt, threat gate | Worm ur-sensor |
| omega_2 | Hippocampus | Logger: what/when/confidence | Records pixel/phoneme attribution |
| omega_3 | Amygdala | Conflict detector (mismatch) | Flags divergence between visual/text attribution |
| alpha_0 | SMA / Frontal | Decision actor | Executes on collapsed attribution |
| alpha_1 | Basal Ganglia | Selector from superposition | Picks winning pixel/phoneme class |
| alpha_inf | LPFC | Superposition generator | All possible pixel/phoneme options |
| pineal | Pineal + SCN | Light detection, temporal anchor | **Visual ur-anchor** — light_detection [0,1] only |
| salience_network | ACC / anterior insula | Gating input flood | Controls which sensory stream dominates |
| dmn | mPFC / PCC | Narrative, self-model | Cross-axis story integration |
| motor_output | M1 + cerebellum | Action execution | Output arm |

**Worm lineage** (from `worm_lineage` key):
- 600 mya: pineal (light detection) → 500 mya: alpha_1 (selection) → 400 mya: omega_2 (logging)
- 350 mya: omega_3 + salience (threat + gating) → 200 mya: motor → 100 mya: DMN → 60 mya: alpha_inf

**Gap**: Pineal has `light_detection [0,1]` only — no wavelength. No acoustic compartment anchor at all.

---

### Physics Nodes

#### Optics (01.00.10) — 11 attributes
refractive_index, transparency, reflectivity, absorption, dispersion, polarization_handling, diffraction_efficiency, interference_pattern_sensitivity, coherence_length, laser_gain, nonlinear_optical_coefficient

`brain_compartment: alpha_inf` | `flag: PHY` | contributes_to: photonics, imaging_systems, spectroscopy

**Gap**: No `wavelength_nm` attribute. Physical grounding for colour exists conceptually (spectroscopy, imaging) but not numerically.

#### Acoustics (01.00.11) — 12 attributes
sound_speed, frequency_response, amplitude, timbre, resonance, harmonic_generation, attenuation, reflection_coefficient, absorption_coefficient, diffraction, interference, doppler_shift

**Gap**: No `frequency_hz` attribute. `frequency_response` is relative capability, not absolute Hz.

#### Electromagnetism (01.00.02) — 14 attributes
charge, E_field_strength, B_field_strength, induction, capacitance, inductance, resistance, conductivity, permittivity, permeability, polarization, magnetization, EM_sensitivity, radiation_emission

Potentially relevant for pixel sensor physics (CCD/CMOS) — no direct pixel application defined.

---

### Sensory Neuroscience (02.02.11)

#### Vision (02.02.11.00) — 8 attributes
visual_acuity, color_discrimination, contrast_sensitivity, temporal_resolution, spectral_sensitivity (categorical), light_adaptation_speed, motion_detection, binocular_disparity

`brain_compartment: omega_2` | `flag: MED` | oral_verb_map: PRIMITIVE/INFERRED/OBSERVED

These are **perceptual capabilities**, not signal decomposition values. Spectral_sensitivity is categorical, not wavelength-valued.

**Gap**: Need wavelength_nm, luminance, hue, saturation, edge_density, pixel_cluster_size, rgb_mean.

#### Audition (02.02.11.01) — 6 attributes
hearing_range, frequency_discrimination, intensity_discrimination, temporal_resolution, spatial_hearing, echolocation_capability

**Gap**: Perception attributes, not signal metrics. Need: frequency_hz, amplitude_db, f0_hz, formant_1/2/3_hz, voice_onset_time, spectral_centroid_hz, mfcc_energy, zero_crossing_rate.

---

### Linguistic Layers (17 keys)

```
domain_academic, domain_idiomatic, domain_informal, domain_intents,
domain_meta, domain_physics, domain_technical, entities_numerical,
entities_properties, entities_temporal, level_1_graphology,
level_2_morphology, level_3_lexical, level_4_syntax, level_5_semantics,
level_6_pragmatics, level_7_discourse
```

`english_hierarchy` defines 7 levels:
1. Phonology/Graphology — phonemes/chars
2. Morphology — morphemes
3. Lexical — words/lexemes
4. Syntax — phrases/clauses
5. Semantics — sentences/propositions
6. Pragmatics — contextual meaning
7. Discourse — text/conversation

**Phonetics (04.04.00)**: articulatory_precision, acoustic_analysis, perceptual_acuity, transcription_accuracy  
**Phonology (04.04.01)**: phoneme_inventory_complexity, syllable_structure, phonological_processes, tonal_system_complexity

`level_1_graphology` is regex-only — handles punctuation, delimiters, capitalization, shouting, digital_markers, brackets, math/legal symbols. No phoneme inventory or acoustic characteristics.

---

### Tool Axiom — Pixel Pipeline (tools 016–021) ✅✅

| Tool | Command | Purpose |
|---|---|---|
| 010 | --ingest-sprite | Ingest sprite/pixel → PIXEL_MORPHEME patterns + domain attribution via uni_router |
| 016 | --pixel-attr-network | 4-dim attn tensor [domain, token, pixel_cluster, temporal_phase] |
| 017 | --texture-profiler | color_stats (mean/std/dominant/entropy), edge_density, texture_uniformity |
| 018 | --image-cutter | 5 strategies: grid, contour, color, alpha, manual |
| 019 | --texture-classifier | texture_type + confidence |
| 020 | --geo-vocab | 142 tokens, 112 shapes, collapse_depth 7 |
| 021 | --signal-bus-config | Bus topology query |

**Tool 016 attn weight breakdown**: domain_match 0.35, hierarchy_depth 0.25, parent_similarity 0.20, dimension_proximity 0.15, taxonomy_similarity 0.05

**PIXEL_MORPHEME output shape**: morpheme_id, attn_tensor[4], pixel_attribution {sprite_region, pixel_cluster[4], influence_radius, attn_gate}

**Critical gap**: `pixel_cluster[4]` — the 4 values are NOT defined. Three candidate interpretations:
- `[x, y, radius, density]` — spatial
- `[hue, saturation, luminance, edge_density]` — photometric
- `[R_mean, G_mean, B_mean, variance]` — radiometric

The right answer is likely two separate vectors: spatial `[x, y, radius, density]` + photometric `[hue, saturation, luminance, edge_density]`.

---

### Tool Axiom — Audio/Phoneme Tools ❌

**Finding: ZERO phoneme or audio tools exist (tools 010–021 are exclusively image/pixel/geometry).**

No `--extract-audio`, `--phoneme-segment`, `--formant-analysis`, `--mfcc-extract` present.

---

### Variant Schema

```json
"entity_core": {
  "source_type": "text|stl|image|signal|pattern|hybrid",
  ...
}
```

Already supports `"image"` and `"signal"`. 6W1H attribution space exists (7 dimensions). Spatial embedding has 3D, bounding_box, orientation, scale, voxel_resolution, texture_mapping.

**Missing granular subtypes**:
- `"image/pixel_cluster"`
- `"signal/audio_frame"`
- `"signal/phoneme"`

**Missing spatial fields**: pixel_cluster_id, pixel_bounds {x_min/max, y_min/max}, audio_frame_idx, phoneme_idx, phoneme_id

---

### Interdisciplinary Fields (12 nodes: 08.00–08.11)

| Node | Name | Relevance |
|---|---|---|
| 08.00 | Cognitive Science | Cross-domain perception, attention, learning |
| 08.08 | Biosemiotics | **Smallest unit of meaning in any signal** — theoretical home for sensory morphemes |
| 08.09 | Zoosemiotics | Cross-species signal use — evolutionary grounding for sensory primitives |
| 08.10 | Phenomenology | qualia_intensity, perceptual_intentionality, gestalt_organization — perceptual primitives |
| 08.11 | Dimensional Studies | Not yet fully audited |

**Biosemiotics (08.08)** is the correct theoretical anchor for "smallest unit of meaning in any sensory signal." It is where the concept of sensory morpheme (PIXEL_MORPHEME, PHONEME_MORPHEME) sits academically.

---

### Geometric Manifestation (tools/3d_generation/Geometric_manifestation/)

33 files including `geomega_final.json`, `omega_signal_bus_v001.json`, `domain_routing_bridge.json`, `wormega.md`, `geomega_formal.md`, `random_insights.md`, `universal_taxonomy.json`

**Key findings**:
- `omega_signal_bus_v001.json` is an earlier standalone version of the signal bus — architecturally identical to the one embedded in `uni_router_taxonomy.json`. Confirms the bus design is stable.
- `domain_routing_bridge.json` maps domain slot ranges (Astronomy 0–5999, Biology 6000–11999, ... Physics 54000–59999), GGUF path, tokenizer path — this is the older World_Morph generation bridge, not CDALS-native.
- `wormega.md` + `geomega_formal.md` contain the full "worm as root omega" philosophy and formalized visual lock / attribution collapse theory. Rich reference for understanding the compartment_atlas and Omega signal semantics.
- `universal_taxonomy.json` is only 1.9 KB — a much older stub, NOT the current taxonomy.

**`worm_lineage` key in taxonomy confirms**: pineal is the ur-visual anchor (600 mya light-sensitive spot). Superior colliculus = automatic gaze. PAG = freeze/flight/fight. This is not decorative — it defines which compartment should anchor a visual signal in the routing table.

---

### Summary: What Already Exists vs What's Missing

#### ✅ Already in taxonomy (do NOT add again)
- Signal bus with float32 tensor_flow capable of carrying pixel/audio vectors
- Vision node (02.02.11.00) with perceptual attributes + oral_verb_map
- Audition node (02.02.11.01) with perceptual attributes
- Optics (01.00.10), Acoustics (01.00.11) — physics nodes without Hz/nm values
- Pixel tool pipeline 016–021 including PIXEL_MORPHEME output format
- `source_type: "image|signal"` in variant_schema entity_core
- Biosemiotics (08.08) as theoretical anchor for sensory morpheme concept
- Phenomenology (08.10) with qualia_intensity and gestalt_organization
- 7-level english_hierarchy anchoring L1 = phonemes/graphemes

#### ❌ Missing — needs to be added or extended

**Extend existing nodes**:
- `01.00.10 Optics` → add `wavelength_nm` attribute_potential
- `01.00.11 Acoustics` → add `frequency_hz` attribute_potential
- `02.02.11.00 Vision` → add wavelength_nm, luminance, hue, saturation, edge_density
- `02.02.11.01 Audition` → add frequency_hz, amplitude_db, f0_hz, formant_1/2/3_hz, vot_ms, spectral_centroid_hz, mfcc_energy, zcr

**New sub-nodes**:
- `02.02.11.00.01` "Visual Signal Decomposition" — pixel spatial + photometric primitives
- `04.04.01.01` "Phoneme Primitives" / "Acoustic Signal Decomposition" — formant + MFCC + f0 primitives
- `08.08.xx` "Signal Semiotics" — extend biosemiotics for PIXEL_MORPHEME / PHONEME_MORPHEME meaning units

**Variant schema**:
- Add `"image/pixel_cluster"`, `"signal/audio_frame"`, `"signal/phoneme"` to source_type
- Add pixel_cluster_id, pixel_bounds, audio_frame_idx, phoneme_idx to spatial_embedding

**Signal bus**:
- Add `pixel_vector` signal type: float32×8 [x, y, radius, luminance, hue, saturation, edge_density, cluster_id]
- Add `phoneme_vector` signal type: float32×14 [frequency_hz, amplitude_db, f0_hz, F1, F2, F3, vot_ms, spectral_centroid, mfcc_0–5, zcr]

**Tool axiom**:
- Define `pixel_cluster[4]` contents (currently undefined)
- Add tools 022–025: `--extract-audio`, `--phoneme-segment`, `--formant-analysis`, `--mfcc-extract`

**Native functions**:
- `_audio_to_signal` anchor (pineal or new acoustic compartment)
- `_phoneme_detector` anchor (alpha_inf)
- `_pixel_cluster_classifier` anchor (omega_2 visual stream)

---

### Recommended Taxonomy Addition Sequence

1. Extend physics nodes first (wavelength_nm, frequency_hz) — small, anchors everything else
2. Extend sensory neuroscience nodes (Vision + Audition physical attributes) — wires physics to perception
3. Define `pixel_cluster[4]` contents in tool 016 spec
4. Add `pixel_vector` + `phoneme_vector` to omega_signal_bus
5. Add `02.02.11.00.01` Visual Signal Decomposition sub-node
6. Add `04.04.01.01` Phoneme Primitives sub-node
7. Extend variant_schema source_type + spatial_embedding
8. Add phoneme tool stubs (022–025) to tool_axiom
9. Add native function anchors for audio → signal

This sequence ensures each step builds on the previous anchor — same morphological principle used for the linguistic hierarchy.


---

## 2026-04-24T12:38:00+12:00 — Existing Tool Inventory (Iterate Not Obliterate)

**The previous audit section recommended building things that already exist.** This section corrects that by documenting what is already implemented in `tools/` so future work extends rather than reimplements.

### Overlooked Utilities in tools/

| File | Lines | What it does | Overlap with audit recommendations |
|---|---|---|---|
| `tools/omega_signal_bus.py` | 197 | Python impl of OmegaSignalBus — EMA doubt, salience gate, ring-buffer logger, thread-safe | Audit said "add pixel_vector/phoneme_vector to bus" — **this is the file to extend** |
| `tools/reaction_engine.py` | 260 | Pattern co-activation reaction engine — ReactionStep/ReactionResult, co-activation matrix, graceful degrade | Audit ignored this; it IS the routing layer |
| `tools/self_teach.py` | 695 | SelfTeachEngine — coherence-modulated LR, interference penalty, weight entropy, co-activation matrix | Audit recommended building this — **already exists** |
| `tools/taxonomy_driver.py` | 335 | TaxonomyDriver — bridge from uni_router_taxonomy.json + master_regex.json to generation params | Audit implied this was missing — **it is not** |
| `tools/game/image_front.py` | 299 | measurement_report_to_sample() — blob measurements → taxonomy node_id slots (05.00.01 geometry, 02.02.11.02 vision, 07.03 visual arts) | Audit proposed building this — **already exists** |
| `tools/game/control_loop.py` | 245 | Attribution-gap resolution — ACCEPT/DEFER/REROUTE/SUPPRESS based on gate/gap from taxonomy | Audit missed this entirely |
| `tools/game/self_learning_loop.py` | 452 | Schema-conditioned self-learning — gap_analyzer → dictionary_lookup → sixw1h_expand → retrain | Audit missed this entirely |
| `tools/game/training_loop.py` | 518 | BagOfWordsEncoder → HD query → slot attribution loss → Adam update | Audit missed this |
| `tools/game/evaluation.py` | 259 | Task metrics + schema-alignment metrics (precision/recall/F1, uncertainty_calibration, gap_coverage, blind_spot_rate) | Audit missed this |
| `tools/game/game_adapter.py` | 593 | GameShell + Exercism mission runner — route() → ryg_gate() → G/Y/R outcomes → gap pairs | Audit missed this |
| `tools/game/substrate/hd_substrate.py` | ~200 | TorchHD substrate — HashTable/Graph/Memory/BundleSequence at D=10000, MAP algebra | Audit missed this |
| `tools/3d_generation/omega_state_runtime.py` | ~1600 | Full OmegaStateRuntime — DIVE/SETTLE/COLLAPSE/EMIT cycle, CollapseState, SignalBus, InferenceCycle | NOT yet wired to CDALS main loop |

### Key Public APIs

**`tools/omega_signal_bus.py`**
- `OmegaSignalBus(doubt_init=0.3, salience_init=0.6)` — instantiate
- `.emit(signal_type, value, source_id)` — doubt_coefficient | salience_gate | conflict_flag | attribution_tag
- `.snapshot()` → `{doubt, salience, event_count}`
- `OmegaEvent` dataclass: signal_type, value, source_id, timestamp, doubt_after, salience_after

**`tools/reaction_engine.py`**
- `ReactionEngine(state_path, coact_path=None, bus=None)` 
- `.react(text, trigger_pattern_id) → ReactionResult`
- `ReactionResult`: input_text, trigger_id, domain, steps, used_coact

**`tools/taxonomy_driver.py`**
- `TaxonomyDriver()` — loads from Data/profiles/json/
- `.sentence_end_chars()` → set
- `.discourse_connectors()` → list
- `.domain_temperature(node_id, gate) → float`
- `_flatten_nodes(obj)` → `{node_id: node_dict}` for full taxonomy walk

**`tools/game/image_front.py`**
- `measurement_report_to_sample(report, schema_version) → UniSample`
- Maps blob measurements to slots: 05.00.01 (geometry), 05.00.04 (topology), 05.00.09 (graph theory), 05.02.11.02 (computer vision), 02.06 (botany), 02.03 (zoology), 01.00.00 (mechanics), 07.03 (visual arts)
- `_shape_activation(measurements)`, `_topo_activation(measurements)` — per-blob score functions

**`tools/game/control_loop.py`**
- `resolve_slots(slots, gate_index, relation_graph) → {accepted, deferred, rerouted, suppressed}`
- `route_slot(slot, gate_val, gap_threshold, contributes_to_list) → routing_decision`
- `apply_routing(sample, **kwargs) → enriched_sample`
- Loads `main/build/gate_index.json` + `main/build/relation_graph.json`

**`tools/game/game_adapter.py`**
- `route(text, model, top_k=3) → list[(node_id, score)]`
- `ryg_gate(pred_nid, schema_nodes, activation) → "G"|"Y"|"R"`
- `run_missions(source, task_type, ckpt) → run_file_path`

### Docs Already Written

| File | Content |
|---|---|
| `docs/proposals/Proposal-image-gen-v001.md` | Full spec: flood_fill, edge_detection (Sobel), Zhang-Suen skeletonization, convex hull — pure Python + Pillow. Schema categories: TREE_BRANCH, ANIMAL_LIMB, FREE_RIGID. Articulation types. Success criteria. |
| `docs/spec/multimodal-integration-spec.md` | Canonical weight format (.bin), manifest.json schema, crossaxis_log.jsonl, recognition lock formula, 10-step implementation sequence |
| `docs/discussion/multimodal_roadmap_discussion.md` | Language L0-L7 ↔ Visual L0-L7 parallel, recognition lock concept, 5-axis roadmap |

### Correct Interpretation for Next Steps

The previous audit recommended adding things like:
- "Add `pixel_vector` + `phoneme_vector` to omega_signal_bus" → **extend `tools/omega_signal_bus.py`**
- "Add `measurement_report_to_sample` image pipeline" → **`tools/game/image_front.py` already does this**
- "Add control loop for ACCEPT/DEFER/REROUTE" → **`tools/game/control_loop.py` already does this**
- "Build self-teaching loop" → **`tools/self_teach.py` already exists (695 lines)**
- "Build flood_fill + edge_detection" → **`docs/proposals/Proposal-image-gen-v001.md` specifies this in full**

The correct posture is:
1. Understand each existing tool's API
2. Wire tools together where they are not yet connected
3. Extend existing tools minimally where gaps are real
4. Build new files only for what genuinely doesn't exist (e.g. `tools/visual/blob_analyzer.py` implementing the flood_fill spec)


---

## 2026-04-24T_SESSION_C29F — Final Read Pass Complete

**Context:** Pre-compaction final pass to complete reading remaining 600 lines (700–1259) before context wipe.

**Sections newly captured this pass:**

- Anchored 6W1H HD axis design (2026-04-24T09:27:31) — anchored bundles vs random HVs
- Hierarchical inheritance as learning proof mechanism — Mammal→Cow→Beluga G-gate test
- 7-head taxonomy-gated attention architecture (2026-04-24T10:25:52) — attn_tensor_default is all uniform; `main/build/attn_tensors.json` has real weights from schema_compiler.py pass
- Full structural audit (2026-04-24T12:31:00) — all 37 top-level keys enumerated, pixel pipeline tools 016–021 documented, ZERO audio/phoneme tools confirmed, existing Python tools inventory (omega_signal_bus.py, reaction_engine.py, self_teach.py, taxonomy_driver.py, image_front.py, control_loop.py, self_learning_loop.py, training_loop.py, evaluation.py, game_adapter.py, hd_substrate.py, omega_state_runtime.py)

**Key findings captured in COMPACTION_CONTEXT_20260424.md:**
- Signal bus ↔ transformer forward pass mapping table
- Compartment atlas with worm_lineage timeline
- All fields currently ignored (6 high-value wiring targets)
- GGUF translator design corrected for all rubber-duck issues
- parts/config/ file inventory

**Status:** READ_COMPLETE — all 1259 lines consumed.

---

## 2026-04-24T18:19:22+12:00 — 6W1H Is Infinite: Hierarchical Attribution, Cross-Domain Convergence, and the Measurable Grounding Floor

**Context:** User correction — 6W1H was being treated as 7 flat equal channels (D/7 equal slices in training_loop.py). This is wrong. The architecture is hierarchical, recursive, and grounded in measurable physical phenomena at domain intersections.

---

### 1. The 6W1H dependency graph is a 2-level hierarchy, NOT 7 equal axes

From `6w1h_dependency_graph` in the taxonomy:

```
L1 — Primitive observation axioms (no dependencies, can be asked of anything):
  WHAT   → entity / definition / identity
  WHERE  → spatial / contextual position
  WHEN   → temporal position / sequence

L2 — Derived relational axes (require L1 results to be meaningful):
  WHY    depends_on: [WHAT, WHERE]   → causal explanation of an entity in a context
  WHO    depends_on: [WHERE]         → agent within a context
  HOW    depends_on: [WHAT, WHEN]    → process by which an entity changes over time
  WHICH  depends_on: [WHAT, WHERE]   → discriminant selection among entities in a context
```

L2 axes are NOT parallel to L1. WHY is only answerable once you know WHAT exists and WHERE. HOW is only answerable once you know WHAT exists and WHEN (what changes over time). Treating all 7 as equal-weight slices of a hypervector destroys this structure.

---

### 2. The hierarchy is potentially infinite at all times

L2 results can be re-queried with L1 axes, generating L3+:

```
L3 examples (L1 applied to L2 results):
  WHAT of WHY    → the nature of a causal mechanism (= reductionist decomposition)
  WHERE of HOW   → the spatial locus of a process (= localization)
  WHEN of WHO    → the temporal presence of an agent (= event attribution)
  WHY of HOW     → why this process and not another (= selection pressure / optimization)
  HOW of WHY     → mechanism of a causal link (= pathway analysis)
  WHO of WHY     → the agent that caused a cause (= causal chain upward)

L4, L5... continue recursively.
```

The recursion is **not unbounded in practice** — it bottoms out when it reaches taxonomy nodes that carry real numeric `attribute_potentials` with physical units (hertz, decibels, meters, joules, kilograms). Those are the **measurable grounding floor**: you cannot recurse past a measurement into something more primitive without leaving the domain of attributable phenomena.

---

### 3. The grounding floor: 2063 attribute types, anchored by physical/anatomical constants

Probe result across all 438 taxonomy nodes:

- **2063 unique `attribute_potential` key types** found across the taxonomy
- **1955 are unique to a single node** — each domain has its own measurable signature
- **4 keys are present in 37 nodes each** (universal meta-attributes): `domain_depth`, `cross_domain_relevance`, `complexity`, `abstraction_level` — these are the taxonomy's own self-describing properties, NOT domain-specific measurements

The richest (most measurable) nodes — the grounding floor anchors:

| Node | Name | Potentials | Example measurements |
|------|------|-----------|---------------------|
| 01.00.11 | Acoustics | 16 | frequency_hz, amplitude_db, spectral_centroid_hz, resonance, doppler_shift |
| 02.01.13 | Electrostatic Ecology | 15 | electrostatic_sensitivity, bioelectric_field_generation, electroreception_acuity |
| 01.00.10 | Optics | 15 | refractive_index, transparency, reflectivity, polarization_handling, wavelength |
| 08.11.03 | Sensory Ecology | 14 | cross_modal_integration, signal_detection_threshold, background_noise_filtering |
| 02.02.11.01 | Audition | 14 | hearing_range, frequency_discrimination, temporal_resolution, echolocation |
| 02.02.11.00 | Vision | 14 | visual_acuity, color_discrimination, temporal_resolution, spectral_sensitivity |
| 01.00.02 | Electromagnetism | 14 | electric_charge, magnetic_field_strength, capacitance, inductance |
| 01.00.00 | Classical Mechanics | 14 | mass, inertia, momentum, force_generation, energy, work_capacity |
| 04.04.01.01 | Phoneme Primitives | 13 | frequency_hz, amplitude_db, f0_hz, formant_F1/F2/F3_hz, vot_ms, mfcc_energy |

**Physical constants nodes (Classical Mechanics, Electromagnetism, Quantum Mechanics, Optics, Acoustics) are domain-universal** — any entity that exists physically MUST satisfy at minimum the Classical Mechanics axioms (mass, energy, force). Any entity that communicates acoustically MUST satisfy Acoustics axioms. This creates a mandatory grounding floor that prevents the recursion from floating off into pure abstraction.

---

### 4. Cross-domain convergence: morpheme = phoneme when attributed to the same entity pathway

Phoneme Primitives (04.04.01.01) and Acoustics (01.00.11) share **4 exact attribute_potential keys with identical numeric values and units**:

```
frequency_hz:        base=1000.0,  range=[20.0, 20000.0],  unit='hertz'   ← IDENTICAL
amplitude_db:        base=60.0,    range=[0.0, 140.0],      unit='decibels' ← IDENTICAL
spectral_centroid_hz: base=2000.0, range=[50.0, 10000.0],  unit='hertz'   ← IDENTICAL
zero_crossing_rate:   base=0.1,    range=[0.0, 1.0],        unit='normalized' ← IDENTICAL
```

This is not coincidence. It is the structural encoding of the claim: **a phoneme IS an acoustic event**. The Linguistics domain (04.xx) and the Physics domain (01.xx) independently converge on the same measurement when describing the same physical phenomenon from their respective positions in the taxonomy.

This is what "morpheme = phoneme when attributed to the same entity pathways" means architecturally:
- A word's phonetic realization (L1 grapheme → L2 morpheme → phoneme node 04.04.01.01) and its acoustic physics (signal → Acoustics node 01.00.11) are two taxonomy paths reaching the **same attribute-potential signature**.
- When a model routes both through the HD space and their query_hvs are close to the same node cluster, **the system has discovered cross-domain meaning equivalence** — not because it was told "phoneme = sound wave" but because the attribute vectors converge.

The same principle applies across all sensory modalities:
- Visual morpheme (PIXEL_MORPHEME) → Vision (02.02.11.00) → Optics (01.00.10): `spectral_sensitivity`, `wavelength` convergence
- Proprioceptive signal → Equilibrioception → Classical Mechanics: `force`, `acceleration` convergence
- Text semantic → Biosemiotics (08.08): `meaning_construction`, `code_duality` — the abstraction layer above all sensory modalities

---

### 5. What gap_analyzer currently misses vs what it should do

**Current gap_analyzer (tools/gap_analyzer.py):**
- Sees: L1-L6 linguistic surface via regex (graphemes, morphemes, lexical items, syntax patterns, semantics markers, pragmatics)
- Cannot see: attribute-potential gaps — when a concept is invoked in domain context but the measurable constants that ground it are absent from the query or the model's attributed state

**What a taxonomy-aware gap analyzer should do:**
1. Route text tokens through taxonomy nodes (HD encoder → top-k node_ids)
2. For each matched node, read its `attribute_potentials` — these are the measurable phenomena the domain says SHOULD be attributable
3. Compare attributed potentials from the current query/session against what the node declares measurable
4. Flag as a gap: any attribute_potential key whose value is at or near its default `base` but whose domain context implies it should be known (e.g., querying "whale hearing" but never having attributed a `frequency_hz` value)
5. Apply 6W1H hierarchy: L1 gaps (WHAT is not known) are more critical than L2 gaps (WHY is not known), because L2 answers depend on L1 being resolved first

---

### 6. Implication for training_loop channel weighting

The current `channel_weighted_scores()` in `training_loop.py` divides D=10000 into 7 equal 1428-dim slices and weights each by `attn_tensors[node, 7]`. This is wrong in two ways:

1. **Equal dimension allocation** assumes all 7 axes carry equal information density — they don't. L1 axes (WHAT/WHERE/WHEN) are prerequisites; they should have higher prior weight in routing, not equal weight.

2. **Flat per-node weighting** (attn_tensors[node, 7]) applies axis weights independently per node. But L2 axis weights should be **conditioned on L1 scores**: WHY is only meaningful if WHAT and WHERE are already high-confidence.

**Correct routing order (to implement in fix-probe-taxonomy):**
```
Step 1 — L1 probes (parallel, unconditional):
  what_score  = cosine(bind(query_hv, what_axis_hv), node_hvs)
  where_score = cosine(bind(query_hv, where_axis_hv), node_hvs)
  when_score  = cosine(bind(query_hv, when_axis_hv), node_hvs)

Step 2 — L2 probes (conditional on L1):
  why_score   = cosine(bind(query_hv, why_axis_hv), node_hvs)   * gate(what_score * where_score)
  who_score   = cosine(bind(query_hv, who_axis_hv), node_hvs)   * gate(where_score)
  how_score   = cosine(bind(query_hv, how_axis_hv), node_hvs)   * gate(what_score * when_score)
  which_score = cosine(bind(query_hv, which_axis_hv), node_hvs) * gate(what_score * where_score)

Step 3 — Composite score per node:
  score[n] = attn_w[n, WHAT]*what[n] + attn_w[n, WHERE]*where[n] + attn_w[n, WHEN]*when[n]
           + attn_w[n, WHY]*why[n] + attn_w[n, WHO]*who[n]
           + attn_w[n, HOW]*how[n] + attn_w[n, WHICH]*which[n]
```

The `gate()` function is a soft product: `sigmoid(L1_product - threshold)`. This ensures L2 axes cannot dominate when L1 is uncertain.

---

### 7. What "limited to common structures" means as the bounding constraint

The recursion in 6W1H is infinite in theory but bounded in practice by what the taxonomy declares measurable. The **common structures** are:

- **Physical constants nodes** (Classical Mechanics, EM, QM, Thermodynamics) — every physical entity must satisfy these
- **Sensory measurement nodes** (Acoustics, Optics, Vision, Audition) — every communicating entity must satisfy these  
- **Anatomical/organismal composites** (Anatomy, Biophysics, Molecular Biology) — every biological entity must satisfy these
- **Mathematical formalism nodes** (Logic, Statistics, Geometry) — every computable/describable entity must satisfy these

These nodes are the "joints" where domain intersection is guaranteed. Cross-domain routing is reliable ONLY when it passes through one of these grounding nodes. A query that activates only high-abstraction nodes (Philosophy, Metaphysics) without passing through ANY measurement anchor has escaped the grounding floor and entered hallucination territory — this is exactly what the `gate_default: "R"` / `gate_default: "Y"` / `gap_threshold` system in the taxonomy is designed to flag.

The signal_bus `doubt_coefficient` signal (omega_0 → salience_network → omega_3) is the runtime analog: when confidence in L1 attribution is low, the doubt propagates before any L2 inference is attempted.

---

**Status:** ARCHITECTURAL_CLARIFICATION — supersedes prior flat-channel interpretation of 6W1H.

## 2026-04-24T18:30+12:00

**Session:** Ph24 close-out synthesis — the overlooked potential surfaced and recorded.

This entry records the key architectural synthesis from the Ph24 session, after completing:
- Anchored axis HV implementation (build_axis_hvs + axis_projected_scores wired)
- Taxonomy weight_vector cleanup (all 7 dims consistent, attn_bias_vector 4→7-dim)
- Full birds-eye plan audit across SQL, plan.md, docs/, and tools/gguf/
- ADR-001 marked implemented; routing_pipeline.md fully rewritten; research_phases.md extended

### The overlooked potential

After completing Ph24 (anchored axis HVs) and reviewing all plans, a synthesis emerged:

**The uni_router always contained the full system.** What has been built is correct. What
was overlooked is that the 6W1H attribution mechanism has infinite cross-domain potential
that was never activated, and the path to activate it was already present in the taxonomy.

Specifically:

1. **6W1H is not 7 flat channels** (recorded as ADR-005 in earlier pass, 2026-04-24T18:19).
   The L1→L2 dependency hierarchy means each L2 axis is *gated* by its L1 prerequisites.
   Current `axis_projected_scores()` treats all 7 as equal — this is the next fix target.

2. **Each attention head is a sensory pipeline.** The `morph_os_attn_hooks` section defines
   HR-01 to HR-07: domain-anchored hook points each with a 7-dim attn_tensor. The taxonomy's
   `morph_os_native_functions.6w1h_instantiation` step 2 calls
   `initialize_attn_biases_from_uni_router_hooks` — this was designed from the start but never
   implemented in Python. Wiring these hook points makes each head domain-specialized: routing
   into Physics activates the Physics hook's attn_tensor bias. The head becomes a sensory channel
   aliased against a known domain structure.

3. **Cross-domain inferential routing via attribute_potential cosine similarity.** The 2063
   unique attribute keys are the measurable signatures of each domain. When two nodes share
   identical attribute keys at matching base values (Acoustics and Phoneme Primitives share
   `frequency_hz`, `amplitude_db`, `spectral_centroid_hz`, `zero_crossing_rate`), their attribute
   vectors converge to cosine similarity → 1.0. This convergence, emitted via
   `omega_signal_bus.attribution_tag`, IS the cross-domain inferential link. The model does not
   need to be told "a phoneme is a sound" — the shared attribute vectors prove it structurally.

4. **The alias_map closes the LoRA back-translation loop.** `main/build/alias_map.json` maps
   1406 domain words to taxonomy node_ids. Each node_id maps to `attn_w[node_id]` = 7-dim axis
   attribution vector. So: game session `<think>` tokens → alias_map → node_ids → axis profiles.
   And after LoRA fine-tuning on game JSONL: LoRA δW → activated token directions → alias_map
   back-translation → updated axis_hvs. Both the LLM and the HD routing layer update together.

5. **The oral_verb_map is pre-written coaching.** 9 coaching states per node (PRIMITIVE/INFERRED/
   OBSERVED × gap/unknown/full), each with plain-English text specific to that concept at that
   confidence level. `_coach_react()` was inventing coaching; the taxonomy already wrote it.

6. **morph_defaults.6w1h_dependency_order per node is the canonical hop sequence.** The taxonomy
   declared the axis traversal order for every node. The hop chain was using argmax(attn_w) — an
   approximation. Use the node's own declared order instead.

### Why this was overlooked

The implementation work (Ph01-Ph24) progressed depth-first: build the HD substrate, compile the
taxonomy, train the encoder, wire CoT, fix axis HVs. Each phase looked at the parts needed for
that phase. The signal_bus, attn_hooks, oral_verb_map, compartment model, attribute_potential
vectors, and 6w1h dependency graph were always there in node_table.json — they were compiled
correctly by schema_compiler.py and always available at runtime. They were simply never read
by generator.py or game_adapter.py because those scripts were built for routing correctness
first, routing coherence second.

The synthesis: **routing correctness (Ph24) is now established. Routing coherence (the
overlooked potential) is the next frontier.** The taxonomy provides the full coherence surface.
No new design decisions are required — only wiring.

### New todos created in this session

| Todo ID | What it activates |
|---------|------------------|
| `l1-gated-l2-axis-scoring` | L1→L2 soft gating in axis_projected_scores() |
| `attribute-cosine-inferential` | Attribute vector cross-domain routing via signal_bus |
| `attn-hook-sensory-pipeline` | HR-01 to HR-07 domain bias hooks wired into hop_chain() |
| `gguf-lora-weave-back` | LoRA δW → alias_map → HD axis update loop |
| `compartment-aware-hop-chain` | alpha_inf/omega_2/omega_3 compartment-differentiated hop behaviour |
| `oral-verb-map-coach` | oral_verb_map per node sourced in _coach_react() |
| `l1-hop-bootstrap` | morph_defaults.6w1h_dependency_order drives axis selection |
| `signal-bus-doubt-wiring` | omega_signal_bus.py doubt/salience/conflict wired to inference |

### Verified state at session close (Ph24)

- `main/src/generator.py`: axis_projected_scores() at hop-0, conflict_flag uses axis dot product
- `parts/uni_router_taxonomy.json`: all 7 dims have weight_vector; attn_bias_vector is 7-dim
- `docs/architecture/adr-001-no-random-hd-axes.md`: status = Implemented 2026-04-24
- `docs/specs/routing_pipeline.md`: fully rewritten for axis_projected_scores
- `docs/research_phases.md`: Ph24 + Ph24b added
- 27/27 tests passing
- Baseline audit avg score 0.543 (false confidence) → post-fix avg score 0.107 (honest uncertainty)
- Encoder retraining needed to align weights with axis directions (no training run executed)

**Status:** SYNTHESIS — integration path for overlooked taxonomy potential now documented.

---

## 2026-04-24T19:16:07+12:00 — gguf_to_scratchpad.py Audit: What I Found and What Is Wrong

**Context:** Pre-implementation audit of `tools/gguf/gguf_to_scratchpad.py` before rewriting it.
The purpose: document the current state honestly before touching the file, so the direction is
correct and no assumptions are smuggled in under a rewrite.

---

### What I read

At `2026-04-24T19:16` I read `tools/gguf/gguf_to_scratchpad.py` in full: all 690+ lines.
I also read the sampled structure of `main/dist/sessions/session_20260424_044335.jsonl` and
`main/data/guides/game_run_20260424_052020.jsonl` to understand what env signals look like.

---

### What the file currently does

`gguf_to_scratchpad.py` ingests a GGUF model file and seeds `scratch_pad.json` with tensor
statistics and probe scores. The pipeline is:

1. Read a SHA-256 checksum of the GGUF file from `_PROBE_DIR/gguf_checksum.txt`.
2. Load domain probe grades from text files in `_PROBE_DIR` — one `.txt` file per domain run,
   format: `Grade: B | Score: 74 | Domain: Mathematics | SECTION { ... }`.
3. Load the GGUF with `GGUFReader`, extract `blk.N.{role}` tensors.
4. For each tensor: compute weight statistics (mean, std, entropy, 8-bin cam signature).
5. Build scratchpad entries under static domain bucket keys.
6. Merge into `scratch_pad.json`.

---

### The three hardcoded maps — and why they are wrong

**`HOOK_DOMAIN_MAP` (6 entries):**
```python
HOOK_DOMAIN_MAP = {
    "Sentence_Structure": "neural_network",
    "Factual_Accuracy":   "mathematics",
    "Semantic_Accuracy":  "semantic_systems",
    "Completeness":       "neural_network",
    "Relevance":          "mathematics",
    "Redundancy":         "neural_network",
}
```

This maps Reasoning_Attribution hook names to scratchpad domain strings. It is static and
hand-authored. It has no relationship to the taxonomy's domain structure — "neural_network" and
"mathematics" are arbitrary string labels, not taxonomy compartments or node paths.

**`PROBE_TO_SCRATCH` (10 entries):**
```python
PROBE_TO_SCRATCH = {
    "Mathematics":      "mathematics",
    "Physics":          "mathematics",
    "Chemistry":        "mathematics",
    "Computer Science": "neural_network",
    "Biology":          "neural_network",
    "Astronomy":        "neural_network",
    "History":          "analysis",
    "Philosophy":       "analysis",
    "Literature":       "semantic_systems",
    "Economics":        "planning",
}
```

This maps human-readable probe domain names (from the `.txt` filenames) to scratchpad bucket
strings. Completely hardcoded. "Biology" → "neural_network" has no basis in the taxonomy —
Biology lives under `life_sciences`, `brain_compartment: omega_2`. "Physics" → "mathematics"
is wrong — Physics lives under `physical_sciences`, `brain_compartment: alpha_inf` mostly.

**`role_to_domain` (6 entries, inside `main()`):**
```python
role_to_domain = {
    "attn_norm":    "neural_network",
    "attn_q":       "neural_network",
    "attn_k":       "neural_network",
    "attn_v":       "neural_network",
    "attn_output":  "neural_network",
    "ffn_norm":     "mathematics",
    "ffn_gate":     "mathematics",
    "ffn_up":       "mathematics",
    "ffn_down":     "mathematics",
}
```

This maps GGUF tensor role names to domain buckets. Entirely static — every attention tensor goes
to "neural_network", every FFN tensor goes to "mathematics". There is no probing of what those
attention heads are actually weighted toward in the taxonomy. The existing `morph_os_attn_hooks`
in `control_surfaces.json` already assigns specific taxonomy domain paths to attention tensors.
This static map ignores all of that.

**The static scratchpad bucket list:**
```python
new_entries: Dict[str, List[dict]] = {d: [] for d in [
    "neural_network", "mathematics", "analysis", "semantic_systems", "general", "planning"
]}
```

6 hardcoded strings. Not derived from the taxonomy's actual domain structure. The taxonomy has
9 domain trees (foundations, physical_sciences, life_sciences, medical_and_health_sciences,
human_sciences, formal_sciences, applied_sciences, arts_and_humanities, interdisciplinary_fields)
and 10 brain_compartments. These 6 strings are a hand-rolled subset with no systematic basis.

---

### The stale paths

```python
_HERE      = Path(__file__).parent                            # tools/gguf/
_VARIANTS  = _HERE / "variants"                               # tools/gguf/variants/ — wrong
_PROBE_DIR = Path.home() / "Trainer" / "Models" / "Morph0.1-10m-Babble" / "exports" / "gguf" / "probe"
_GGUF_PATH = Path.home() / "Trainer" / "Models" / "Morph0.1-10m-Babble" / "exports" / "gguf" / "Morph0.1-10m-alpha.q8_0.gguf"
_SCRATCH   = _VARIANTS / "scratch_pad.json"
_REPORT    = _VARIANTS / "gguf_seed_report.json"
```

- `_VARIANTS` points to `tools/gguf/variants/` — the scratchpad lives at `main/dist/` (or
  `main/build/`), not here. This path is wrong.
- `_PROBE_DIR` and `_GGUF_PATH` point to `~/Trainer/Models/Morph0.1-10m-Babble/...` which is
  from a prior training environment. The correct GGUF output path comes from
  `export_base_to_gguf.py`'s output, which uses the morph_manifest paths.
- The pattern_master dir (`_PM = _HERE / "pattern_master"`) is not used by `main()` at all.

---

### The hardcoded global anchor

```python
"gguf_summary": {
    "tensors": 290, "blocks": 24, "params": 494032768,
    "dtypes": {"Q8_0": 169, "F32": 121},
    "roles":  {"attn": 5, "ffn": 4, "per_block": 9},
}
```

These numbers are hardcoded from whatever model was used when this file was originally written
(Morph0.1-10m-Babble). They will be wrong for any other model. They should be computed from the
actual GGUF being read.

---

### What the env signals (JSONL) actually contain

`main/dist/sessions/session_20260424_044335.jsonl` has this structure per turn:
- `role: "model"` turn includes `cot_trace`: array of hop records with `node`, `node_name`,
  `axis`, `axis_next`, `score`, `compartment`, `salience_gate`, `conflict_flag`, `cycle_state`
- `role: "coach"` turn includes `guide_id`, `schema_nodes`, `dominant_dim`, `difficulty`

`main/data/guides/game_run_20260424_052020.jsonl` has this structure per record:
- `guide_id`, `task_type`, `difficulty`, `primer`, `schema_nodes`, `pred_node`, `pred_score`,
  `gate` (R/Y/G), `retry_gate`, `top3` (list of [node_id, score]), `cot_trace` (full hop records)

These are **live routing signals**. Each game run record tells us which nodes were most activated
(`top3`, `pred_node`), what the confidence was (`pred_score`, `gate`), and which compartments
were traversed (`cot_trace[*].compartment`). This is far richer than probe domain text files.

The `cot_trace` records include `salience_gate`, `conflict_flag`, and `cycle_state` —
exactly the signals that `omega_signal_bus.py` emits. These JSONL records ARE the bus output
serialized to disk. Reading them back is not "loading historical data" — it is reconstructing
the signal bus state at the time of the run, which is the "ephemerals × self-state deltas"
the user described.

---

### What I think is wrong (summary)

The file was written to seed a scratchpad from GGUF weight statistics. That is structurally
correct as a concept. The problem is that every domain assignment in the file is done without
consulting the taxonomy. The file treats the taxonomy as irrelevant — GGUF tensors → static
bucket names, probe domain names → static bucket names, Reasoning_Attribution hooks →
static bucket names. None of these mappings go through the 435-node taxonomy or the 7
hook points defined in `control_surfaces.json` or the compartment model.

The deeper problem: the file probes the WRONG signals first. It starts from a probe `.txt`
file whose domain names are already hand-labelled. But the taxonomy itself has domain structure.
Before consulting any external probe, the correct approach is:

1. Read the GGUF tensor layer names (`blk.N.attn_q`, `blk.N.attn_k`, etc.)
2. Look up which taxonomy domain each attention head position corresponds to via
   `morph_os_attn_hooks.attn_tensor_domain_keys.domains` in `control_surfaces.json`
3. For each block, compute weight statistics and attribute them to the taxonomy domain node,
   not to a hardcoded string like "neural_network"
4. Then read session JSONL to find which nodes/compartments were most active recently —
   those are the "hot" pathways that should get higher salience in the scratchpad
5. Use game run JSONL to find which nodes had gate=G (confirmed knowledge) vs gate=R
   (failed routing) — the G-gated nodes are the confident anchors for the next inference cycle

Only after those three sources are exhausted should any static fallback apply.

---

### What the generator.py work already provides

This is important: the coherence stack built this session already implemented the taxonomy-side
of this lookup:

- `attn_hook_map`: loaded from `control_surfaces.json`, 7 hooks, maps taxonomy paths to 7-dim
  attn bias tensors. This is the lookup that `gguf_to_scratchpad.py` should be using instead
  of `HOOK_DOMAIN_MAP` and `role_to_domain`.
- `_match_hook(nid)`: longest-prefix lookup of hook paths. The same logic should be used to
  map GGUF tensor block indices to taxonomy domains — block 0-7 likely maps to foundational
  domain hooks (HR-01: foundations/metaphysics), block 8-15 to physics/biology hooks, etc.
- `attr_hvs`: built from `slot_definitions.json` — per-node attribute vectors. The GGUF
  scratchpad entries should carry `attr_sim` to the active inference trace, not just entropy.
- `OmegaSignalBus.recent_log()`: the ring buffer of attribution_tag events from the last N
  turns. The most recent hops in this log should seed the scratchpad's "hot" entries.

The generator.py work produced the live routing signal. `gguf_to_scratchpad.py` should read
the outputs of that routing (the session JSONL) and translate them into scratchpad form
using the taxonomy as the domain key, not a hardcoded string map.

---

### Decision: what the rewrite should do

Not recorded as implemented yet. Recorded as intention:

1. **Paths**: derive from morph_manifest (`_M.paths[...]`) or relative to sandbox root.
   `_VARIANTS` → `main/dist/`. GGUF path → from manifest export target or CLI arg.

2. **Domain routing for tensors**: load `control_surfaces.json` → `attn_tensor_domain_keys.domains`
   (6 domain families: meta_cognition, physics, biology, ecology_electrostatic, formal_systems,
   ethics_creation). Each domain family has a `gpt_context_window` and an `attn_tensor`. Map
   `blk.N.attn_*` layers to domain families by comparing the block index range to the hook
   points — early blocks → foundational, middle → physics/bio, late → formal/ethics. Do NOT use
   `role_to_domain` hardcoded map.

3. **Domain routing for probe scores**: use the taxonomy's `flag` distribution and
   `brain_compartment` distribution to determine which scratchpad domain a probe domain maps to.
   `Mathematics` → `formal_sciences` (flag: FRM) → `omega_2` compartment. Not "mathematics"
   string. Use `node_table.json` `flag` field as the lookup key.

4. **Session JSONL signals**: read `main/dist/sessions/session_*.jsonl`, extract the last N
   turns' `cot_trace`. For each hop: `node_id`, `compartment`, `salience_gate`, `conflict_flag`.
   Nodes with high `salience_gate` and no `conflict_flag` are confirmed anchors — emit as
   `type: "session_anchor"` entries in the scratchpad.

5. **Game run JSONL signals**: read `main/data/guides/game_run_*.jsonl`, extract records where
   `gate == "G"` (confirmed routing success). Emit as `type: "game_confirmed_route"` entries.
   Records where `gate == "R"` are known failure routes — emit as `type: "routing_gap"` with
   lower weight (TTL=3) so the model is aware of where it fails.

6. **Hardcoded anchor stats**: remove. Compute `tensor_count`, `block_count`, `param_count`
   from the actual GGUF reader output. Never write hardcoded numbers into a report.

7. **WEIGHT_MIX entries**: keep the pattern but derive `probe_domain → scratch_domain` from
   the taxonomy `flag` + `brain_compartment` lookup, not from `PROBE_TO_SCRATCH`.

---

### Correction: 7 hooks are multipliers, not a ceiling

**Added: 2026-04-24T19:21**

In the entry above I wrote: "Whether the GGUF block-index → taxonomy domain mapping can be
reliably derived from 7 attn_hook points alone, or requires a separate alignment probe run."

This framing was wrong. I was treating 7 as a finite coverage limit. It is the opposite.

The 7 hook points are **entry seeds**. Each hook opens into the full 6W1H recursive
attribution hierarchy — L1 probes unconditionally, L2 probes gated by L1, and the recursion
continues without limit, bottoming out at grounded measurable constants (Acoustics, Mechanics,
etc.). The mapping is:

```
7 hooks × (infinite 6W1H recursion grounded at taxonomy constants) = full coverage
```

A GGUF tensor block does not have a static domain. It participates in whichever 6W1H axis
chain is active for the query passing through it. The 7 hooks fire as entry biases; the 6W1H
recursion from those entry points covers any entity, object, concept, or common structure
the model encounters. The question "is 7 enough?" misunderstands the design — 7 is a starting
cardinality that multiplies, not a slot count that limits.

For the scratchpad rewrite: GGUF block entries should carry `hook_entry` (which of HR-01
to HR-07 was the nearest ancestor bias), the 6W1H axis chain traced from that entry, and
per-depth salience — not a single static domain string.

`gguf_to_scratchpad.py` has NOT been modified yet. This entry records the pre-rewrite state
and the intended architecture. The rewrite will implement the 7 points above.

The open question: whether the GGUF tensor block-index → taxonomy domain mapping can be
reliably derived from the 7 attn_hook points, or whether it requires a separate probe run
to align block indices to taxonomy regions. That is the key unknown before the rewrite starts.

**Status:** PRE-IMPLEMENTATION AUDIT — file read, problems documented, direction established.

---

## 2026-04-24T19:31:07+12:00 — How It All Comes Together: Gap Graph → LoRA Pack → Re-Distillation

**Context:** Synthesis of how GGUF embeddings, attention tensors, HD vectors, 6W1H recursion,
LoRA fine-tuning, and re-distillation form one coherent pipeline. This answers: "how does what
we built bottom-up connect to what LoRA pipelines already do well?"

---

### The core problem LoRA solves that we haven't leveraged

Standard LoRA fine-tuning achieves coherent model updates because it:
1. Freezes the base model's broad knowledge
2. Adds low-rank adapters (δW = B × A) to selected weight matrices
3. Trains ONLY on the targeted examples — the rest is preserved
4. Generalisation is checkable: same-domain examples NOT in the training set should route
   correctly after training — not memorisation, structural learning

We have all the pieces to direct this mechanism with taxonomy precision. The gap is not in the
LoRA infrastructure (which works) — it is in the gap→dataset→verify chain between our taxonomy
and the training loop.

---

### How each GGUF layer type maps to the taxonomy

**`token_embd.weight` — embedding matrix:**
- Row N = the model's representation of token N in embedding space
- `alias_map.json` (1406 entries): word → taxonomy node_id → `node_hvs.pt[node_id]`
- Gap measurement: for each alias_map word: `cosine(token_embd[word_token_id], node_hvs[node_id])`
  Low cosine → embedding is not aligned with taxonomy placement → embed_gap
- If the embedding for "Mammal" doesn't point toward life_sciences/zoology, every downstream
  attention operation on "Mammal" starts from the wrong place. LoRA on the correct node chain
  propagates the fix through all downstream layers automatically.

**`blk.N.attn_q/k/v/output` — 7 attention heads:**
- Designed to map to the 7 6W1H axes (WHAT/WHERE/WHEN/WHY/WHO/HOW/WHICH)
- `control_surfaces.json` → `attn_tensor_domain_keys.domains` gives domain-level bias vectors:
  e.g. meta_cognition `[0.94, 0.91, 0.93, 0.89, 0.143, 0.143, 0.143]` — dominant WHAT/WHERE/
  WHEN/WHY, low WHO/HOW/WHICH (a meta-cognition domain is primarily definitional + causal)
- Gap measurement: probe model with node-representative input → observe which head activates
  strongest → compare to node's declared dominant axis in `attn_tensors.json`
  Mismatch = axis alignment gap. The 7 hook points are the 7 entry seeds for this probe.
  7 seeds × infinite 6W1H recursion = full coverage of any entity/concept/structure.
- LoRA on 6W1H-structured examples (L1 examples representing a single axis cleanly) re-aligns
  head weights toward their declared axis roles.

**`blk.N.ffn_gate/up/down` — feed-forward layers:**
- The "knowledge store" — these encode factual/relational patterns
- After LoRA on a domain's attribute_potential chain, these weights shift toward encoding the
  relationships declared in that chain
- `ffn_norm` entropy = knowledge concentration. High entropy → spread across many patterns
  (undertrained/confused). Low entropy → converged on specific patterns.
- `gguf_context_translator.py` currently divides 24 blocks across 10 domains linearly
  (`_BLOCK_TO_DOMAIN_MAP`). Same problem as `role_to_domain` — static, not taxonomy-derived.
  Correct: measure which blocks activate most strongly for each taxonomy domain's inputs.

**LoRA `δW = B × A`:**
- After fine-tuning on 6W1H-structured data targeting a gap node chain, δW concentrates in
  the matrices that needed to change for that domain
- `alias_map` back-translation: decode most-activated token directions in δW → words → node_ids
  → which taxonomy nodes were updated. This is the "weave back" step: LoRA updates LLM weights;
  back-translation updates HD routing axis_hvs. Both surfaces stay aligned.

---

### The gap graph: what you get from scoring a GGUF

```
Probe 1 — Embedding alignment (alias_map × token_embd × node_hvs):
  embed_gap[node_id] = 1 - cosine(token_embd[alias_map[word]], node_hvs[node_id])

Probe 2 — Axis alignment (attn_tensors × head activations × 7 hooks):
  axis_gap[node_id] = {got: dominant_head, expected: argmax(attn_tensors[node_id])}
  Entry point: 7 hook seeds, each recursing through 6W1H at depth

Probe 3 — Routing failures (game_run JSONL, gate == "R"):
  route_gap[pred_node] += 1   (confirmed routing failure count)

Probe 4 — Salience weakness (session JSONL, salience_gate < 0.4):
  salience_gap[node_id] = salience_gate

→ gap_graph = {
    node_id: {
        embed_gap:    float,   # 0.0 = aligned, 1.0 = misaligned
        axis_gap:     {got, expected} | None,
        route_gap:    int,     # failure count
        salience_gap: float | None,
        depth:        int,     # 6w1h depth where first gap appears
    }
  }
```

This is the audit chain. The taxonomy is the ground truth. The GGUF is the artifact being
measured. The game JSONL is the live behavioural evidence. The gap_graph tells you what the
model doesn't know yet and at what structural depth.

---

### Dataset generation via 6W1H traversal at depth

For each gap node (prioritised by gap score):

```
L1 anchors first (unconditional):
  WHAT  → "What is {node_name}?" → definition + attribute_potentials
  WHERE → "Where does {node_name} occur?" → contributes_to context
  WHEN  → "When does {node_name} apply?" → temporal_verb_allowed_set

L2 derived (only after L1 for this node is in the training set):
  WHY   → "Why does {node_name} behave as it does?" → causal from inherits_from chain
  WHO   → "Who or what exhibits {node_name}?" → agent from relation_graph
  HOW   → "How does {node_name} operate?" → process from attribute_potential mechanism fields
  WHICH → "Which entities are subject to {node_name}?" → discriminant from contributes_to

Cross-domain bridge (for node pairs sharing attribute_potential keys at matching values):
  "{entity} exhibits both {A.name} and {B.name} because they share {shared_key}"
  → this is the convergence training pair that teaches cross-domain attribution

Recursive depth (L3+):
  WHY of HOW → "Why this process and not another?" → selection pressure
  WHAT of WHY → "What IS this causal mechanism?" → reductionist decomposition
  Stop: when arriving at a node with real-unit attributes (the grounded floor)
```

Training pair structure: `(prompt, completion)` where:
- prompt = 6W1H question + parent chain context (inherits_from)
- completion = taxonomy-derived answer + `<think>` block tracing the hop chain

The `<think>` block is critical: it makes routing visible. If the model learns to produce
correct `<think>` traces, routing coherence is verified — not just surface text.

---

### LoRA fine-tune with taxonomy-weighted loss

```python
# Per-hop loss amplification using attn_tensors[node_id][axis]
hop_loss_weight[hop] = attn_tensors[node_id][dominant_axis_for_this_hop]

# WHY hop on a node where attn_tensors[node_id][WHY] = 0.8 → amplify loss × 0.8
# WHAT hop on a node where attn_tensors[node_id][WHAT] = 0.15 → weight × 0.15
```

Without this weighting: model learns surface text patterns.
With it: model learns to activate the correct axis at the correct depth — routing IS the signal.

`tools/game/training_loop.py` already implements `slot_attribution_loss`. It needs to be
connected to `attn_tensors[7]` per node as the loss weight vector — one wiring step.

---

### Translation check: same routing structure, not same text

Before re-distillation, verify:
- Examples ALREADY correctly routed: still route the same way after fine-tune (no regression)
- Examples that were R-gated: gate moves R → Y or Y → G (gap fill confirmed)
- The INVARIANT is the routing path (node chain + axis sequence), not the surface text

"Even if output is garbage text" → if `gate == G` on routing check → attribute_potential
structure was learned → re-distillation produces a variant that uses those routes. Text
coherence follows from routing coherence, not the other way around.

---

### Re-distillation: filling gaps iteratively

```
1. Merge LoRA adapter (merge_and_export.py — already works)
2. Translation check: same-structure routing on hold-out set
3. Export GGUF (export_base_to_gguf.py)
4. Write model card: which nodes moved R→Y, Y→G; 6W1H depths now covered; embed_gap deltas
5. Score new GGUF → new gap_graph
6. Next LoRA pack targets remaining gaps at next 6W1H depth layer
7. Iterate until gap_graph shows embed_gap < threshold AND gate == G on all target nodes
```

Each iteration fills one depth layer: L1 grounding first, then L2 derivation, then cross-domain
bridges, then L3+ recursive depth. The convergence is structural — it stops when taxonomy and
model weights are aligned, which is measurable at every step.

---

### What already exists for this pipeline (tools/gguf/)

| File | What it does | Gap to close |
|------|-------------|-------------|
| `gguf_context_translator.py` | Bottom-up token → attn_norm → ffn_gate tensor builder | Uses static `_BLOCK_TO_DOMAIN_MAP`. Needs taxonomy probe for block→domain. |
| `gguf_to_scratchpad.py` | Tensor stats → scratchpad seeds | 3 hardcoded domain maps (see prior entry). Rewrite pending. |
| `training_data_generator.py` | Training pair generation | Currently OpenCode tool scenarios. Needs 6W1H traversal + taxonomy nodes. |
| `evaluation_engine.py` | Benchmark scoring | Works for probe text files. Needs Probes 1-4 (embed/axis/route/salience). |
| `merge_and_export.py` | LoRA merge → GGUF | Works. Unsloth or CPU fallback. |
| `train_with_unsloth.py` | LoRA training loop | Exists. Missing taxonomy-weighted loss. |
| `runtime_to_training.py` | Runtime logs → training data | Converts tool_call logs. Extend to game_run JSONL → 6W1H pairs. |

**3-4 focused rewrites away from a functional pipeline:**
1. `gguf_to_scratchpad.py` — taxonomy-driven domain routing (gap graph source)
2. `training_data_generator.py` — 6W1H traversal at depth (dataset generation)
3. `evaluation_engine.py` — Probes 1-4 against node_hvs + attn_tensors (gap graph scoring)
4. `train_with_unsloth.py` — taxonomy-weighted loss via attn_tensors[node_id][axis]

`merge_and_export.py` and GGUF export are already functional. This is connecting existing
infrastructure through the taxonomy, not rebuilding.

**Status:** SYNTHESIS — gap→LoRA→re-distill pipeline fully documented. Implementation next.

---

## Pass 10 — 2026-04-27T22:38 — master_regex duplication confirmed + `linguistic_layers` audit

**Trigger:** DICT-T02 implementation prep — reviewing dict-search modules and tracing where regex patterns actually live.

### Finding: `master_regex.json` is a verbatim copy of `linguistic_layers`

Compared `meta_learn/src/config/master_regex.json` against `uni_router_taxonomy.json → linguistic_layers`:

- **Identical top-level keys:** Both have the same 17 sections (level_1 through level_7 + domain_* + entities_*)  
- **Identical subkeys:** Every subsection (e.g. `level_2_morphology.present_participle`) matches exactly  
- **Conclusion:** `master_regex.json` is a stale copy. The taxonomy is the source of truth.

**Impact on dict-search modules:**
- `level1_resolver.py` (GAP-02) was loading `master_regex.json` via stale `gpt_tax/` path. It should load `linguistic_layers` from the taxonomy directly.
- `IntentRouter` in `meta_learn/src/router/intent_router.py` also loads `master_regex.json`. Same fix applies.
- `level2_associator.py` does not load regex directly — unaffected.

### Finding: `6w1h_dependency_graph` is a top-level key

```json
{
  "nodes": [
    {"id": "WHAT",  "level": 1, "depends_on": []},
    {"id": "WHERE", "level": 1, "depends_on": []},
    {"id": "WHEN",  "level": 1, "depends_on": []},
    {"id": "WHY",   "level": 2, "depends_on": ["WHAT", "WHERE"]},
    {"id": "WHO",   "level": 2, "depends_on": ["WHERE"]},
    {"id": "HOW",   "level": 2, "depends_on": ["WHAT", "WHEN"]},
    {"id": "WHICH", "level": 2, "depends_on": ["WHAT", "WHERE"]}
  ]
}
```

Every node's `morph_defaults.6w1h_dependency_order` = `['WHAT','WHERE','WHEN','WHY','WHO','HOW','WHICH']`.

**Axis signal words** (e.g. what triggers assignment of a token to the WHAT axis) are NOT in the taxonomy. They are hardcoded in `level1_resolver._AXIS_SIGNALS`. This is a known gap (GAP-05 in DICT-GAPS.md) — a `6w1h_signals.json` in `default/` is the right fix.

### Finding: `uni_router_state.json` confirmed at `default/uni_router_state.json`

Structure:
```
schema_version: '3.0-design-b-state'
taxonomy_hash: '1782708dd50c'
taxonomy_version: '3.1-taxonomy'
split_date: '2026-04-04T08:11:18.980869+00:00'
nodes: { <435 node ids with per-node runtime state> }
```

All prior read passes that referenced missing `gpt_tax/.../uni_router_state.json` were looking at the wrong path. File exists and is valid. `Level2Associator._load_warm_state()` path fix is trivial.

### All 37 top-level taxonomy keys (confirmed complete)

```
schema, metadata,
foundations, physical_sciences, life_sciences, medical_and_health_sciences,
human_sciences, formal_sciences, applied_sciences, arts_and_humanities,
interdisciplinary_fields,
quests, unknowns, generations, meta,
compartment_atlas, worm_lineage, anatomical_to_omega_map,
6w1h_dependency_graph, temporal_verb_allowed_set,
lint_config, linguistic_layers, taxonomy_reference, variant_schema,
tool_axiom, bash_6w1h_index, morph_bridge, biosphere_schema,
parsed_embeddings, english_hierarchy, academia,
omega_signal_bus, system_signals,
morph_os_attn_hooks, morph_os_native_functions, morph_os_rgy_ptsd,
agent_manifest
```

9 domain buckets (foundations → interdisciplinary_fields) occupy the first several hundred KB.  
Everything after `interdisciplinary_fields` is architecture / runtime / signal / agent metadata.

### Status

- `linguistic_layers` = canonical regex source. `master_regex.json` = stale copy to deprecate.  
- `6w1h_dependency_graph` = axis DAG. Signal words still need a config.  
- `uni_router_state.json` = confirmed at `default/`, 1.1MB, ready for `Level2Associator`.  
- Next: update `DICT-GAPS.md` GAP-01, GAP-02, GAP-03 with corrected targets, then begin inline implementation.

