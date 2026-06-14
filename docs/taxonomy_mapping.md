# Taxonomy Mapping — uni_router_taxonomy.json × uni_router_state.json

Maps the uni_router_taxonomy.json (435 nodes, 37 top-level keys, 2MB) and
uni_router_state.json (domain intersection weights, 1.1MB) for utility in
fine-tuning pipelines, benchmark design, and compartment activation tracing.

---

## 1. Taxonomy Structure

### uni_router_taxonomy.json

**Location:** `legacy/src_000/magi/config/default/uni_router_taxonomy.json`
**Size:** 2,019,796 bytes (~2MB)
**Nodes:** 435
**Top-level keys:** 37 domains

Each node is a structured object with:

| Field | Type | Description |
|-------|------|-------------|
| `node_id` | string | Unique identifier (e.g., "MAG.060.classical_mechanics") |
| `attribute_potential` | dict | Grounded physical/anatomical attributes for domain-specific verification |
| `brain_compartment` | string | Which brain compartment this node belongs to (e.g., "omega_3", "alpha_inf") |
| `gate_default` | string | Starting gate color: "G", "Y", or "R" |
| `gap_threshold` | float | Confidence threshold for GREEN status |
| `inherits_from` | list[str] | Parent nodes this node inherits from |
| `contributes_to` | list[str] | Child nodes this node gates |
| `oral_verb_map` | dict | Coaching text templates for each gate state |

### uni_router_state.json

**Location:** `legacy/src_000/magi/config/default/uni_router_state.json`
**Size:** 1,126,470 bytes (~1.1MB)
**Schema version:** 3.0-design-b-state

Contains **domain intersection weights** — how strongly each domain pair interacts.
These weights serve as the **hard prior** for cross-compartment communication gating.

---

## 2. Attribute Potential → Grounding Mapping

The taxonomy provides 2,063 unique `attribute_potential` keys. Each key maps to
a physical or anatomical constant node, providing a **measurable foundation**
that prevents hallucinated attributions.

### Physical Grounding Examples

| Domain | attribute_potential Key | Grounded In | Verification |
|--------|------------------------|-------------|--------------|
| Classical Mechanics | `mass_kg` | kg (SI) | Range: 0 to 1e30 kg |
| Classical Mechanics | `velocity_ms` | m/s | Range: 0 to c (3e8 m/s) |
| EM | `frequency_hz` | Hz | Range: 0 to 1e24 Hz |
| EM | `wavelength_m` | m | Range: 1e-15 to 1e15 m |
| Acoustics | `sound_level_db` | dB | Range: 0 to 194 dB (atmospheric limit) |
| Optics | `refractive_index` | dimensionless | Range: 0.5 to 5.0 |
| Thermodynamics | `temperature_k` | K | Range: 0 to 1e32 K (Planck) |

### Anatomical Grounding Examples

| Domain | attribute_potential Key | Grounded In |
|--------|------------------------|-------------|
| Anatomy | `vestibular_roll_deg` | degrees |
| Anatomy | `proprioceptive_joint_angle` | degrees |
| Anatomy | `motor_command_N` | Newtons |

**Significance:** The attribute-matching cross-attention in TaxonomyGPT is gated by these
attribute_potentials. A node about "Optics" with `refractive_index` won't be matched
by a query about "Classical Mechanics" — this is the **domain-isolation mechanism**
that prevents cross-domain hallucination.

---

## 3. Compartment → Node Assignment

The taxonomy assigns each node to a `brain_compartment`. In the current taxonomy
(src_001 version), two main compartments are used:

| Compartment | Role | Training Weight | Node Count (approx) |
|-------------|------|-----------------|---------------------|
| `omega_3` | Conflict detector (input boundary, high priority) | 1.00 | ~200 |
| `alpha_inf` | Possibility generator (deep associations, lower priority) | 0.55 | ~150 |
| `salience_network` | Salience detection | 0.95 | ~30 |
| `omega_2` | Secondary conflict | 0.80 | ~20 |
| `alpha_0` | Baseline associative | 0.70 | ~20 |
| `dmn` | Default mode (resting state) | 0.35 | ~15 |

### Mapping to 8 Brain Compartments (Canonical)

The two-compartment taxonomy (omega_3/alpha_inf) maps to the 8-compartment canonical model:

| Taxonomy Compartment | Canonical Compartment | Rationale |
|---------------------|----------------------|-----------|
| `omega_3` (conflict) | Thalamus + Limbic | Input gating + emotional valence = conflict detection |
| `alpha_inf` (possibility) | Frontal + Parietal | Executive planning + spatial binding = possibility generation |
| `salience_network` | Parietal + Temporal | Spatial + episodic = salience |
| `omega_2` (secondary) | Cerebellar | Refinement = secondary check |
| `alpha_0` (baseline) | Occipital + Brainstem | Input encoding = baseline |
| `dmn` (resting) | Temporal (consolidation) | Rest = replay/schema extraction |

---

## 4. Compartment Training Weights

From `legacy/src_001/magi/config/schema_compiler.py` — the `COMPARTMENT_TRAIN_WEIGHT` dict
determines per-compartment loss weighting during training:

```python
COMPARTMENT_TRAIN_WEIGHT = {
    "omega_3":           1.00,   # Conflict detector — highest priority
    "salience_network":  0.95,   # Salience — near-highest
    "omega_2":           0.80,   # Secondary conflict
    "alpha_0":           0.70,   # Baseline associative
    "alpha_inf":         0.55,   # Possibility generator — lower weight (exploratory)
    "dmn":               0.35,   # Default mode — lowest (resting/background)
}
```

These weights are multiplied by a depth multiplier based on the node's position
in the taxonomy tree. Nodes deeper in the inheritance chain get lower multipliers
(their training signal is weaker because they derive from parent nodes).

---

## 5. Domain Intersection Weights (uni_router_state.json)

The `uni_router_state.json` contains weights for **cross-domain interactions**.
These govern how strongly one domain's nodes influence another domain's gating.

### Schema

```json
{
  "schema_version": "3.0-design-b-state",
  "taxonomy_hash": "1782708dd50c",
  "taxonomy_version": "3.1-taxonomy",
  "intersections": {
    "classical_mechanics": {
      "em": 0.35,
      "acoustics": 0.15,
      "optics": 0.05,
      ...
    },
    ...
  }
}
```

### Utility in Fine-Tuning

1. **Cross-compartment gating**: The intersection weight between domain A and domain B
   determines how strongly a GREEN-locked node in A boosts confidence for contributes_to
   nodes in B.

2. **Curriculum staging**: Domains with low intersection weights should be introduced
   later in the curriculum (they're harder to connect). High-weight pairs are
   "near transfer" — they can be co-trained early.

3. **Load balancing**: In the MoE router, the domain intersection weight biases
   which compartments compete for a token. A token tagged with domain A has
   higher router probability for compartments containing nodes from domains with
   high intersection to A.

4. **Doubt baselines**: Each domain pair has a doubt_baseline derived from the
   intersection weight: `doubt_baseline = 1.0 - intersection_weight`. Strongly
   connected domains have low doubt (confident cross-domain inference).

---

## 6. Inheritance Graph → Training Data Generation

The `inherits_from` and `contributes_to` edges form a DAG over the 435 nodes.
This graph can generate training data:

### Positive Pairs (should co-activate)
- Parent node GREEN → child node boosted (G-lock propagation)
- Nodes in same domain → higher co-attention weight
- Nodes with high domain intersection → allowed cross-attention

### Negative Pairs (should not co-activate)
- Nodes in domains with zero intersection weight
- Nodes with conflicting attribute_potentials
- L2 nodes whose L1 prerequisites aren't grounded

### Curriculum Sequencing
1. **Level 0**: Train only on nodes from top-level domains (high in tree, generic)
2. **Level 1**: Add domain-intersection pairs with weight > 0.5
3. **Level 2**: Add pairs with weight 0.2–0.5
4. **Level 3+**: All pairs, including low-weight cross-domain

---

## 7. Build Artifacts (Schema Compiler Output)

The schema compiler (`src/magi/config/schema_compiler.py`, to be adapted from v003)
compiles `uni_router_taxonomy.json` into these build artifacts:

| Artifact | Format | Shape/Size | Purpose |
|----------|--------|------------|---------|
| `node_hvs.pt` | Torch tensor | [N, 10000] | Prefix-compositional HD vectors for cross-attention |
| `attn_tensors.json` | JSON | [N, 7] | Per-node axis weight vectors (7 = one per 6W1H axis) |
| `gate_index.json` | JSON | N entries | Per-node gate defaults and gap_threshold |
| `relation_graph.json` | JSON | N entries | inherits_from + contributes_to edges |
| `slot_definitions.json` | JSON | N entries | attribute_potential keys per node |
| `compartment_index.json` | JSON | N entries | brain_compartment assignment per node |
| `training_weights.json` | JSON | N entries | compartment_weight × depth_multiplier per node |

### attn_tensors Derivation

For each node, the `attn_tensors[node, 7]` vector is derived from the node's
attribute_potential keys:

```
attn_tensors[n, 0] = Σ weight of WHAT-related attributes
attn_tensors[n, 1] = Σ weight of WHERE-related attributes
attn_tensors[n, 2] = Σ weight of WHEN-related attributes
attn_tensors[n, 3] = Σ weight of WHY-related attributes
attn_tensors[n, 4] = Σ weight of WHO-related attributes
attn_tensors[n, 5] = Σ weight of HOW-related attributes
attn_tensors[n, 6] = Σ weight of WHICH-related attributes
```

This tensor is what the SixW1HRouter uses to compute `axis_bias[b,t,n]` =
`attn_tensors[n, axis_ids[b,t]]` — the per-token, per-node taxonomy prior
injected into attention scores.

---

## 8. Integration with Fine-Tuning Pipeline

### Phase 1: Taxonomy Load
```python
from magi.config import TAXONOMY_DIR
taxonomy = json.load(open(TAXONOMY_DIR / "uni_router.json"))
state = json.load(open(TAXONOMY_DIR / "uni_router_state.json"))
```

### Phase 2: Build Artifacts
```python
from magi.config.schema_compiler import main_compile
main_compile(taxonomy_path=..., output_dir=BUILD_DIR)
# Produces: node_hvs.pt, attn_tensors.json, gate_index.json, relation_graph.json,
#           slot_definitions.json, compartment_index.json, training_weights.json
```

### Phase 3: Model Loading
```python
config = HumGPTConfig.from_preset("tiny")
model = HumGPTForCausalLM(config)
model.load_taxonomy_artifacts(BUILD_DIR)  # Freezes taxonomy as buffers
```

### Phase 4: Fine-Tuning
- Frozen taxonomy biases remain fixed
- Only compartment weights + router + LM head are trained
- Training weights from `training_weights.json` applied as per-node loss multipliers
- Domain intersection weights from `uni_router_state.json` applied as cross-compartment gating biases
