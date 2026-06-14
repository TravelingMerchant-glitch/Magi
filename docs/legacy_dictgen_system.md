# Legacy DictGen System — Pre-Transformer 6W1H Pipeline

**Date:** 2026-06-15
**Source:** v003 experiments CLI (`cli.py`), `level1_resolver.py`, `level2_associator.py`
**Reference files in this repo:** `origin/resources/core/dict/`, `legacy/src_001/magi/dictgen/`

---

## 1. What It Is

A fully working, deterministic, pre-transformer 6W1H reasoning system. No neural model.
Just a 102K-word Webster's dictionary + 358-node taxonomy + 6W1H association graph.

Query: "What is Photosynthesis?"
Output: 140 `<think>` blocks (7 axes × 20 words), 100-link association graph, grounded response.
**Latency: under 1 second. Deterministic.**

---

## 2. Architecture

```
CLI (cli.py)
  │
  ├── Level 1 (':1' command)
  │   └── level1_resolver.py
  │       ├── Dictionary lookup (102,217 entries)
  │       ├── Taxonomy node matching (358 nodes)
  │       └── Output: entity bundle {entities, axis_ids, taxonomy_nodes}
  │
  └── Level 2 (':2' command, default)
      └── level2_associator.py
          ├── Association graph builder
          │   ├── Taxonomy contributes_to / inherits_from links
          │   ├── Dictionary cross-reference detection
          │   └── 6W1H dependency graph (WHAT→WHERE→WHEN→WHY→HOW→WHICH)
          ├── <think> block emission (one per entity per axis)
          ├── Markov chain transport (optional)
          └── Output: {think_trace, association_graph, level2_response}
```

---

## 3. The Think Cycle

For each entity in the query, the system emits 7 `<think>` blocks — one per 6W1H axis:

```
<think axis=WHAT step=135>
  entity:    assimilation
  semantics: identity/definition — what this entity IS
  taxonomy:  Acoustics[physical_sciences], Neuropharmacology[life_sciences]
  associations (4):
    [WHAT] → process  []
    [WHAT] → water  [shared]  "via Galactic Astronomy"
    [WHAT] → chlorophyll  [shared]  "via Galactic Astronomy"
</think>
```

Each think block carries:
- **entity:** the word being analyzed
- **axis:** which 6W1H dimension this block addresses
- **semantics:** human-readable description of what this axis means for this entity
- **taxonomy:** which domain nodes matched (e.g., "Acoustics[physical_sciences]")
- **associations:** linked entities with relationship type (cross_ref, shared) and provenance

After all think blocks, a `<delta>` block summarizes what was gained in this cycle:

```
<delta cycle=1 step=148>
  6W1H coverage:
    filled:  ['HOW', 'WHAT', 'WHEN', 'WHERE', 'WHICH']
    gained:  ['HOW', 'WHEN', 'WHERE', 'WHICH']
    empty:   ['WHO', 'WHY']
  gaps_tried:    20
  gaps_resolved: 20
  gaps_failed:   0
</delta>
```

---

## 4. The Association Graph

Entities are linked by two relationship types:

### cross_ref
Entity A's dictionary definition **contains** entity B.
Example: "photosynthesis" definition contains "process" → `photosynthesis ──cross_ref──> process`
Weight: 0.7 (definition-derived)

### shared
Entity A and entity B share a taxonomy domain.
Example: "dioxide" and "photosynthesis" both tagged with Organic Chemistry →
`dioxide ──shared──> photosynthesis "via Organic Chemistry"`
Weight: 0.8 (taxonomy-derived — stronger signal)

---

## 5. Response Generation

The response is assembled from the association graph:
1. Start with the highest-weight WHAT association (definition of the main entity)
2. Follow cross_ref links to expand the definition with related entities
3. Follow shared links to add domain context
4. Format as a coherent paragraph with [AXIS] annotations

The output is fully deterministic — same query always produces the same response.
No sampling, no temperature, no hallucination possible — every claim is grounded
in a dictionary definition or taxonomy node.

---

## 6. Comparison with Current MAGI Architecture

| Feature | Legacy DictGen (Level 2) | Current MAGI (Phase 5) |
|---------|------------------------|------------------------|
| **Knowledge source** | 102K-word dictionary | 435-node taxonomy + learned embeddings |
| **Entity resolution** | Dictionary lookup (exact match) | InterrogativeTokenizer (spaCy POS/NER) |
| **Axis assignment** | 6W1H signal words + morpheme rules | Rule-based tokenizer → learned classifier (planned) |
| **Association** | cross_ref (definition overlap) + shared (taxonomy domain) | TaxonomyCrossAttention + gate_mask |
| **Inference** | Deterministic graph traversal | Learned transformer forward pass |
| **Think blocks** | Emitted by Level2Associator | Tracked via ActivationTrail journal |
| **Response** | Definition-grounded assembly | DPM-gated sampling (D/P/M modes) |
| **Latency** | < 1 second | ~100ms (forward pass) |
| **Hallucination** | Impossible (deterministic) | G/Y/R gates structurally block it |
| **Learning** | None (static) | Full gradient-based training |

The legacy system proves the **concept works without ML**: 6W1H-grounded reasoning produces coherent, attributable responses from a structured knowledge base. MAGI's goal is to **learn** this behavior from data while preserving the structural guarantees (gates, axis grounding, attribution trail).

---

## 7. Iteration Pathways (6W1H Documents → MAGI)

### 7.1 Replace Dictionary with Learned Embeddings
- Legacy: exact-match dictionary lookup
- MAGI: `OccipitalExpert.token_embedding` learns entity representations from data
- The axis tags from the tokenizer serve the same role as the legacy's 6W1H signal words

### 7.2 Replace Deterministic Graph with Learned Attention
- Legacy: cross_ref/shared graph traversal
- MAGI: `TaxonomyCrossAttention` with frozen node HVs — same structural prior, learned routing
- The G/Y/R gate replaces the legacy's explicit confidence thresholds

### 7.3 Preserve Think Blocks as Activation Trail
- Legacy: `<think>` blocks emitted by the associator
- MAGI: `ActivationTrail` dataclass logged to journal — same data, structured for query
- The REPL's `:trail` command (planned) provides the same visibility as legacy's `<think>` output

### 7.4 Preserve Determinism Where It Matters
- Legacy: fully deterministic (same query → same response)
- MAGI: D-mode (Deterministic) for GREEN-gated tokens, P-mode for YELLOW
- The gate state determines when determinism is safe vs when probability is needed

---

## 8. Key Files in This Repo

| File | Path | Role |
|------|------|------|
| `level1_resolver.py` | `origin/resources/core/dict/` | Dictionary lookup + taxonomy routing |
| `level2_associator.py` | `origin/resources/core/dict/` | Association graph + think block emission |
| `language_runner02.py` | `origin/resources/core/dict/` | REPL with `:think`, `:gap`, `:steps` commands |
| `cli.py` | `experiments/v003/src/ui/` | Full CLI with 15 commands |
| `batch_dict_traces.py` | `src/magi/training/utils/` | Batch L1+L2 extraction from dictionary |
| `6w1h_signals.json` | `legacy/src_000/magi/config/default/` | 6W1H signal word mappings per axis |
| `uni_router_taxonomy.json` | `data/taxonomy/` | 435-node taxonomy (canonical) |

---

## 9. The "Level System" Interface

The legacy CLI has two levels:
- **`:1`** — Dictionary + taxonomy lookup only (no associations, no think blocks). Fast, literal.
- **`:2`** — Full 6W1H association graph + think blocks + grounded response. The "thinking" mode.

This maps to MAGI's curriculum:
- **L0 (Sensorimotor):** Equivalent to legacy `:1` — entity identity only
- **L1-L2 (Spatial/Episodic):** Equivalent to legacy `:2` — associations forming
- **L3-L5 (Causal/Procedural/Self-Modelling):** Beyond legacy capabilities — learned reasoning

The `:1`/`:2` interface is preserved in MAGI's planned REPL as `:level 0` through `:level 5`.
