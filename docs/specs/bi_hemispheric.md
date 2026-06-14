# C5: Bi-Hemispheric Shared Space

**Priority:** MEDIUM
**Source claim:** User-described concept — "probabilistic + deterministic model pair sharing morphological potential. True novelty triggers full assembly; known patterns use SHA lookup for fast inference."
**Reference:** `docs/PROJECT.md` OC2, forekit legacy design

---

## 1. What This Is

A dual-model architecture where:

**Left Hemisphere (Deterministic):**
- Rule-based, axiom-constrained inference
- Uses frozen taxonomy with hard R/Y/G gates
- Fast, safe, explainable
- Good for: known patterns, domain-constrained QA, safety-critical paths

**Right Hemisphere (Probabilistic):**
- Learned, data-driven inference
- Uses compartment MoE with soft attention
- Creative, generative, flexible
- Good for: novel patterns, open-ended generation, creative association

**Shared Morphological Space:**
- Both hemispheres project into the same hidden dimension
- Patterns recognized by the deterministic side get a SHA hash
- When the probabilistic side encounters a known SHA, it bypasses full computation
- When the pattern is novel, the probabilistic side does full inference and the
  deterministic side extracts a new pattern → new SHA entry

---

## 2. Architecture Sketch

```
Input
  │
  ├──► Deterministic Hemisphere (fast path)
  │    ├── SHA lookup: known pattern?
  │    ├── YES → return cached output (sub-ms)
  │    └── NO  → signal "novelty" to probabilistic side
  │
  └──► Probabilistic Hemisphere (slow path — only on novelty)
       ├── Full compartment MoE forward pass
       ├── Generate output
       └── Extract pattern → register SHA in deterministic side
```

### 2.1 SHA Pattern Hashing
- Hidden state representation → hash function → fixed-length key
- Pattern store: {SHA_key: (output_logits, gate_state, confidence, timestamp)}
- Collision handling: if SHA matches, verify with cosine similarity > 0.95
- Eviction: LRU with minimum trust weight threshold

### 2.2 Novelty Detection
- Deterministic side: SHA miss → novelty signal
- Signal bus: `BusSignal.NOVELTY_DETECTED` emitted
- Probabilistic side activated only on novelty
- After inference: new pattern registered with trust weight from gate state

### 2.3 Multi-Session Accumulation
- Pattern store persists across sessions (writable to alias_map.json)
- G-gated patterns promoted to permanent (via SessionPromoter)
- Cross-session SHA lookups enable transfer learning across tasks
- Session deltas: only novel patterns from each session are stored

---

## 3. Expected Benefits

| Benefit | Mechanism |
|---------|-----------|
| **Inference speed** | Known patterns: SHA lookup (sub-ms) vs full forward pass (10-100ms) |
| **Safety** | Deterministic side provides hard constraints; probabilistic side only runs when safe |
| **Continual learning** | New patterns accumulate without catastrophic forgetting (stored, not retrained) |
| **Explainability** | Deterministic path has full audit trail: which SHA, which node, which gate |
| **Resource efficiency** | Probabilistic model only runs on novelty — most tokens in routine text are known patterns |

---

## 4. Integration Points

### 4.1 With Forekit Framework
The legacy forekit's environment-side orchestration is the prototype for this —
the `<think>` blocks, coach injection, and template updates would be replaced by
the deterministic hemisphere. The probabilistic model is the current HumGPTForCausalLM.

### 4.2 With EpisodicStore
The SHA pattern store IS the episodic store — patterns are stored with trust metadata.
Retrieval is SHA-keyed rather than cosine-similarity-keyed for deterministic lookup.

### 4.3 With Signal Bus
New signal types needed:
- `NOVELTY_DETECTED` — SHA miss, probabilistic inference triggered
- `PATTERN_REGISTERED` — new SHA entry created
- `CACHE_HIT` — deterministic path served response

---

## 5. Current Implementation Status

**Not implemented.** This is a design concept. Components that exist and could serve as building blocks:
- `EpisodicStore` (cosine retrieval — could add SHA-keyed retrieval)
- `SessionPromoter` (G-gated promotion — pattern for SHA promotion)
- `CognitiveSignalBus` (can add NOVELTY_DETECTED signal type)
- `GateLogic` (trust thresholds for pattern eviction)

---

## 6. Open Questions

1. **Hash function?** SHA-256 of hidden state? Locality-sensitive hash for fuzzy matching?
2. **Pattern granularity?** Token-level? Phrase-level? Episode-level?
3. **Cold start?** Initially empty pattern store — everything is novel. How long to warm up?
4. **Pattern staleness?** How to detect when a stored pattern is outdated (model has changed)?
5. **Cross-session pattern sharing?** Multi-user? Privacy implications?
