# C10: 7-Dimension Attention Tensor Upgrade

**Priority:** HIGH
**Source claim:** `docs/legacy_assessment.md` — "the legacy system uses 4-dim attn tensors and the new system needs 7-dim"
**Implementation:** `src/magi/gating/sixw1h_router.py` (uses 7-dim attn_tensors [N,7]),
`src/magi/model/attention/interrogative_attention.py` (applies 7-dim axis biases)

---

## 1. What This Is

The legacy dictgen/v003 systems used 4-dimensional attention tensors (WHAT, WHERE, WHEN, HOW).
The HUM-GPT architecture requires the full 7-dimension mapping:
WHAT, WHERE, WHEN, WHY, WHO, HOW, WHICH.

Each of the 435 taxonomy nodes has a 7-dim weight vector `attn_tensors[N, 7]` representing
how strongly that node relates to each interrogative axis. This tensor is:
- **Not learned** — it's pre-computed from the taxonomy node's attribute_potentials
- **Injected as bias** — added to attention scores before softmax
- **Per-token** — the axis of the current token selects which column to use

---

## 2. How the 7-Dim Tensor Works

### 2.1 Derivation from Taxonomy

For each node, `attn_tensors[n]` is a 7-element vector where each element is the
sum of weights of that axis's related attribute_potentials:

```
attn_tensors[n, 0] = Σ weight of WHAT-related attributes  (identity, entity)
attn_tensors[n, 1] = Σ weight of WHERE-related attributes (spatial, location)
attn_tensors[n, 2] = Σ weight of WHEN-related attributes  (temporal, sequence)
attn_tensors[n, 3] = Σ weight of WHY-related attributes   (causal, motivation)
attn_tensors[n, 4] = Σ weight of WHO-related attributes   (agent, person)
attn_tensors[n, 5] = Σ weight of HOW-related attributes   (procedural, method)
attn_tensors[n, 6] = Σ weight of WHICH-related attributes (selective, comparative)
```

### 2.2 Injection into Attention

In `SixW1HRouter.route()`:
```
axis_bias[b, t, n] = attn_tensors[n, axis_ids[b, t]]
```

For a token tagged WHERE (index 1), the bias for node n is `attn_tensors[n, 1]` —
the node's WHERE-axis weight. This biases attention toward nodes whose attribute
profile matches the token's interrogative role.

### 2.3 Interaction with InterrogativeAttention

In `InterrogativeAttention`, each axis has a learnable bias added to Q/K/V:
- `axis_q_bias[7, H]` — per-axis Q bias (WHAT biases Q most strongly)
- `axis_k_bias[7, H]` — per-axis K bias (WHERE biases K most strongly)
- `axis_v_bias[7, H]` — per-axis V bias (WHEN biases V most strongly)

These are learned during training — they encode the model's understanding of which
projections are appropriate for each interrogative role.

---

## 3. Integration Points

### 3.1 With Schema Compiler
The schema compiler (`origin/resources/core/compiler/schema_compiler.py`, to be adapted)
needs to produce the 7-dim `attn_tensors.json` from the taxonomy. Currently the
attribute_potential keys must be mapped to 7 axis weights — this mapping is the
core of the upgrade.

### 3.2 With TaxonomyCrossAttention
`taxonomy_cross_attention.py` accepts `axis_bias [B,T,N]` — the per-token, per-node
prior computed by SixW1HRouter from the 7-dim tensor. This is the production use of
the 7-dim tensor in the forward pass.

### 3.3 With Training
The 7-dim tensor is frozen (not trained). However, the `axis_q_bias`, `axis_k_bias`,
`axis_v_bias` in InterrogativeAttention ARE trained — they learn to use the 6W1H
decomposition from data.

---

## 4. Current Implementation Status

- **SixW1HRouter:** Uses 7-dim attn_tensors [N,7] — verified working
- **InterrogativeAttention:** Has 7-dim axis biases for Q/K/V — verified working
- **TaxonomyCrossAttention:** Accepts axis_bias [B,T,N] — verified working
- **Schema compiler:** Not yet adapted — produces 7-dim attn_tensors from v003 version, needs update for the canonical 435-node taxonomy
- **Attribute mapping:** The mapping from attribute_potential keys → 7 axis weights is currently uniform (all 1/7). Needs the actual taxonomy-derived weights.

---

## 5. Open Questions

1. **How to map attribute_potential keys to axis weights?** Each of 2,063 unique keys needs a 7-dim weight assignment. Options: (a) manual mapping per domain, (b) learned from data, (c) derived from node axis assignments in taxonomy.
2. **Should the 7-dim tensor ever be fine-tuned?** Currently frozen. Case for fine-tuning: domain-specific usage patterns may differ from taxonomy priors.
3. **Axis bias scaling?** Currently axis_q_bias is scaled by 0.1. Is this the right magnitude relative to learned Q/K/V projections?
4. **Cross-axis interactions?** The decomposition assumes independence between axes. Should there be cross-axis interaction terms?
