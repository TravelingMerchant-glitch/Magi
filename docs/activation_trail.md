# Activation Trail — 6W1H Auditable Episode Tracing

**Specification for:** Per-token/per-episode auditable activation trail showing where data came from,
what it intersected with, when, and why it was attributed — per the 6W1H Represent framework.

**Ref:** `docs/6w1hDocuments/6w1h Represent.txt` — the 4-tier ASTE pipeline:
```
Constant:0 (What/Who → X) → Argument:1 (Where/Which → Y) → Potential:n (When/Why → Z) → Transformation:i (How → §)
```

---

## 1. Concept

Every activation in the MAGI system carries a **trail** — a structured record of:
- **WHAT** initiated this activation (source token, entity, domain node)
- **WHERE** it intersected (which compartment, which taxonomy node, which attention head)
- **WHEN** the intersection occurred (training step, inference cycle, replay epoch)
- **WHY** it was attributed (confidence score, gate color, trust weight, L1/L2 dependency chain)
- **HOW** it transformed (D/P/M mode, compartment routing path, residual contribution)
- **WHO** accumulated the result (session, agent, model version)

This trail is the **auditable record of vector activation provenance** — it answers "why did the model produce this output?" by tracing the activation back through every 6W1H dimension.

---

## 2. Trail Data Structure

### 2a. ActivationTrail (per token)

```python
@dataclass
class ActivationTrail:
    """Full 6W1H trail for a single token activation."""
    token_id: int
    token_text: str
    step: int                    # Training step or inference cycle
    session_id: str
    timestamp: float
    
    # WHAT — source identity
    source_entity: str           # Resolved entity or "UNKNOWN"
    source_domain: str           # Taxonomy domain (e.g., "physics.classical_mechanics")
    source_node_ids: List[str]   # Taxonomy nodes activated
    
    # WHERE — intersection points
    compartment_path: List[str]  # Ordered compartments traversed (e.g., ["OC","PA","FR","MB"])
    attention_heads: List[int]   # Which attention heads fired
    cross_attn_nodes: List[str]  # Which taxonomy nodes were attended to
    spatial_binding: Optional[str]  # ParietalExpert magnitude grid coordinate
    
    # WHEN — temporal position
    cycle_state: str             # InferenceCycleState (PERCEIVE/QUERY/GATE/EMIT/etc.)
    curriculum_level: int        # L0-L5
    epoch: int                   # Training epoch or sleep cycle
    replay_type: Optional[str]   # "REM_like", "NREM_like", or None (wake)
    
    # WHY — attribution
    confidence: float            # [0,1] from resolver
    gate_color: str              # "GREEN", "YELLOW", "RED"
    trust_weight: float          # Accumulated trust weight W_a
    l1_grounded: List[str]       # Which L1 axes were confirmed
    l2_dependencies_met: bool    # Were all L2 prerequisites satisfied?
    doubt_coefficient: float     # From signal bus
    attribution_text: Optional[str]  # Coaching attribution if Y/R
    
    # HOW — transformation
    dpm_mode: str                # "D", "P", or "M"
    residual_contribution: float # Magnitude of residual stream change
    compartment_priorities: Dict[str, float]  # Per-compartment priority weights
    fusion_weight: float         # MotorSignalBus fusion contribution
    
    # WHO — accumulation
    agent_id: str                # Model version or session identifier
    parent_trail_id: Optional[str]  # Previous trail in recursive feedback loop
```

### 2b. EpisodeTrail (per sequence)

```python
@dataclass  
class EpisodeTrail:
    """Aggregate trail for a full sequence/episode."""
    episode_id: str
    tokens: List[ActivationTrail]
    
    # Aggregated metrics
    gate_distribution: Dict[str, int]     # {"GREEN": 45, "YELLOW": 12, "RED": 3}
    compartment_usage: Dict[str, float]   # Per-compartment activation frequency
    axis_coverage: Dict[str, float]       # Per-6W1H-axis coverage [0,1]
    trust_trajectory: List[float]         # Trust weight over time
    surprise_trajectory: List[float]      # Surprise over time (if differential mode)
    
    # Intersection graph
    node_coactivation: Dict[Tuple[str,str], int]  # (node_a, node_b) → co-occurrence count
    compartment_routing: List[Tuple[str,str]]     # (from_compartment, to_compartment) edges
    
    # Coach trail
    coaching_signals: List[Dict]  # All coach blocks emitted during this episode
```

---

## 3. Trail Emission Points

Trails are emitted at specific points in the forward pass and inference cycle:

| Emission Point | What's Recorded | Cycle State |
|---------------|-----------------|-------------|
| Token → Embedding | WHAT (source entity, domain, node_ids) | PERCEIVE |
| Compartment entry | WHERE (compartment entered) | PERCEIVE |
| Attention computation | WHERE (attention_heads, cross_attn_nodes) | QUERY |
| Gate evaluation | WHY (confidence, gate_color, trust_weight, l1_grounded) | GATE |
| Doubt computation | WHY (doubt_coefficient, l2_dependencies_met) | GATE |
| Residual update | HOW (dpm_mode, residual_contribution) | EMIT |
| Compartment fusion | HOW (compartment_priorities, fusion_weight) | EMIT |
| Coaching injection | WHY (attribution_text) | SETTLE |
| Recursive feedback | WHO (parent_trail_id) | SELF_REFERENCE |

---

## 4. Trail Storage & Query

### 4a. Journal Format (JSONL)

Each `ActivationTrail` is written as one JSONL line:
```json
{
  "type": "activation_trail",
  "token_id": 42,
  "token_text": "velocity",
  "step": 1523,
  "what": {"source_entity": "physics.classical_mechanics.velocity", "source_domain": "physics.classical_mechanics", "source_node_ids": ["MAG.060.velocity"]},
  "where": {"compartment_path": ["OC","PA","FR","MB"], "attention_heads": [3,5], "cross_attn_nodes": ["MAG.060.velocity","MAG.061.acceleration"]},
  "when": {"cycle_state": "state_6_emit", "curriculum_level": 2, "epoch": 3},
  "why": {"confidence": 0.87, "gate_color": "GREEN", "trust_weight": 0.82, "l1_grounded": ["WHAT","WHERE"], "l2_dependencies_met": true},
  "how": {"dpm_mode": "P", "residual_contribution": 0.34, "compartment_priorities": {"PA":0.6,"FR":0.3,"MB":0.1}},
  "who": {"agent_id": "hum_gpt_v0.3.0", "parent_trail_id": "trail_1522"}
}
```

### 4b. Query Patterns

**Trace a token's full activation path:**
```python
trails = journal.query(token_id=42, step_range=(0, 2000))
for t in trails:
    print(f"[{t.when.cycle_state}] {t.what.source_entity} → {t.where.compartment_path} ({t.why.gate_color})")
```

**Find all GREEN-gated tokens in a session:**
```python
green_trails = journal.query(gate_color="GREEN", session_id="session_001")
```

**Audit compartment usage distribution:**
```python
from collections import Counter
compartments_used = Counter()
for trail in journal.stream_trails(episode_id="ep_0042"):
    compartments_used.update(trail.where.compartment_path)
```

**Trace why a token was blocked (RED gate):**
```python
red_trails = journal.query(gate_color="RED")
for t in red_trails:
    print(f"Token '{t.token_text}' blocked: confidence={t.why.confidence:.2f}, "
          f"L1_grounded={t.why.l1_grounded}, L2_met={t.why.l2_dependencies_met}")
```

---

## 5. Integration with 6W1H Represent

The trail maps 1:1 to the 4-tier ASTE pipeline from `6w1hDocuments/6w1h Represent.txt`:

| ASTE Tier | Trail Field | Question Answered |
|-----------|------------|-------------------|
| Constant:0 (What/Who → X) | `what.*`, `who.*` | "What entity produced this activation, and who accumulated it?" |
| Argument:1 (Where/Which → Y) | `where.*` | "Where did this activation intersect — which compartment, node, head?" |
| Potential:n (When/Why → Z) | `when.*`, `why.*` | "When did this happen, and why was this attribution made?" |
| Transformation:i (How → §) | `how.*` | "How was this activation transformed — mode, routing, fusion?" |
| Recursive (§ → X_new) | `who.parent_trail_id` | "How does this activation feed back into the next identity state?" |

---

## 6. CLI/REPL Integration

The activation trail is surfaced in the REPL via `:trail` command:

```
> :trail token_42
Token 42: "velocity" (step 1523, L2)
  WHAT:  physics.classical_mechanics.velocity [MAG.060]
  WHERE: OC → PA(attn:3,5) → FR → MB
         cross-attn: MAG.060, MAG.061
  WHEN:  state_6_emit, epoch 3, wake phase
  WHY:   GREEN (conf=0.87, trust=0.82), L1={WHAT,WHERE}, L2=✓
  HOW:   P-mode, residual=0.34, priorities={PA:0.6, FR:0.3, MB:0.1}

> :trail episode_0042 --summary
Episode 0042: 128 tokens, L2, wake
  Gates:    GREEN=98 YELLOW=22 RED=8
  Coverage: WHAT=0.92 WHERE=0.85 WHEN=0.71 WHY=0.63 HOW=0.45 WHO=0.38 WHICH=0.81
  Top compartments: OC(128) PA(112) TE(89) FR(76) MB(128)
  Coaching signals: 3 (2 YELLOW, 1 RED)
  Surprise: mean=0.12, max=0.41, trajectory=[...]
```
