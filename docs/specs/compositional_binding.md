# C9: Compositional Binding Triples

**Priority:** MEDIUM
**Source claim:** `docs/abstract.md` — "ParietalExpert magnitude nodes encode (subject, relation, object) triples with distance-aware similarity"
**Related:** `docs/differential_mode.md` (compositional binding store)

---

## 1. What This Is

The ParietalExpert's taxonomy cross-attention naturally forms (subject, relation, object)
triples when processing text:
- **Subject:** WHAT-tagged entity token → bound to taxonomy node
- **Relation:** HOW/WHERE-tagged token → cross-attends between subject and object
- **Object:** WHAT-tagged entity token → bound to taxonomy node

These triples are the compositional building blocks of structured knowledge.
They are stored in the EpisodicStore with distance-aware similarity for retrieval.

---

## 2. Data Structure

### 2.1 Triple Format
```python
@dataclass
class BindingTriple:
    subject_node: str       # taxonomy node ID (e.g., "MAG.060.velocity")
    relation: str           # axis name (WHERE, HOW, WHY, etc.)
    object_node: str        # taxonomy node ID
    subject_hidden: Tensor  # [H] hidden state at subject position
    relation_hidden: Tensor # [H] hidden state at relation position
    object_hidden: Tensor   # [H] hidden state at object position
    confidence: float       # from gate state
    spatial_distance: float # for WHERE relations (magnitude grid distance)
    temporal_distance: int  # for WHEN relations (token position delta)
```

### 2.2 Distance-Aware Similarity

For WHERE relations: `similarity = cosine(h_s, h_o) * exp(-spatial_distance / scale)`
For WHEN relations: `similarity = cosine(h_s, h_o) * exp(-temporal_distance / scale)`
For WHY/HOW relations: `similarity = cosine(h_s, h_o)` (no distance penalty)

This means: "The cat sat on the mat" binds (cat, WHERE, mat) with a spatial distance
penalty — the further apart the entities, the weaker the binding.

---

## 3. Extraction Process

During the forward pass, when the ParietalExpert processes a token sequence:

1. Detect WHAT-tagged tokens → these are subject/object candidates
2. Detect WHERE/WHEN/HOW/WHY-tagged tokens → these are relation candidates
3. For each relation token, find nearest subject (left) and object (right) WHAT tokens
4. Form triple: (subject, relation, object)
5. Compute confidence from gate state of subject + relation + object nodes
6. Store in EpisodicStore with trust weight

---

## 4. Integration Points

### 4.1 With ParietalExpert
The ParietalExpert's `mag_embeddings` are the taxonomy node embeddings that serve
as the binding target for subject/object tokens. The cross-attention weights encode
which nodes are "bound" to which tokens.

### 4.2 With EpisodicStore
Triples are stored as patterns in the episodic store:
- Key: concatenation of [subject_hidden, relation_hidden, object_hidden]
- Value: triple metadata (node IDs, confidence, distances)
- Trust weight: minimum of (subject_confidence, relation_confidence, object_confidence)

### 4.3 With Schema Extraction
During NREM replay, frequently co-occurring triples form schemas:
- `(cat, WHERE, mat)`, `(dog, WHERE, floor)`, `(bird, WHERE, tree)` → schema: `(animal, WHERE, surface)`
- The VAE's latent space should cluster these structurally similar triples

### 4.4 With 6W1H Acceleration
The binding triples ARE the structural encoding of 6W1H learning:
- WHAT tokens bind to taxonomy nodes → entity grounding
- WHERE tokens form spatial bindings → spatial reasoning
- WHEN tokens form temporal bindings → episodic sequencing
- WHY/HOW tokens form causal/procedural bindings → reasoning

The more triples stored, the faster the model can retrieve known patterns.

---

## 5. Current Implementation Status

**Not implemented.** Building blocks that exist:
- `ParietalExpert`: cross-attention to taxonomy nodes — can extract attention weights
- `EpisodicStore`: pattern storage — can store triple vectors
- `InterrogativeTokenizer`: axis tagging — identifies WHAT/WHERE/WHEN tokens
- `SixW1HRouter`: axis-to-node routing — maps tokens to taxonomy nodes

---

## 6. Open Questions

1. **Triple extraction during training or post-hoc?** During training → online learning. Post-hoc → cleaner but delayed.
2. **How many triples per sequence?** Every possible pair? Only adjacent? Only same-clause?
3. **Confidence threshold for storage?** Only store GREEN-gated triples? Allow YELLOW?
4. **Triple retrieval during inference?** Should the model attend to stored triples?
5. **Relation directionality?** (cat, WHERE, mat) ≠ (mat, WHERE, cat)? Or symmetric?
