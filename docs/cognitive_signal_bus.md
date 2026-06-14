# Cognitive Signal Bus — 40 Hz Inference Cycle Specification

## Overview

The Cognitive Signal Bus is the central orchestrator of HUM-GPT. It runs a **40 Hz inference cycle** with 8 discrete states, each corresponding to a phase of interrogative resolution. It wires together the 8 brain-compartment experts, manages EMA tracking of doubt/salience/conflict, emits G/Y/R coaching signals, and controls developmental staging.

## Biological Grounding

The 40 Hz (gamma band) frequency is chosen because:
- Gamma oscillations (30-80 Hz) in the brain are associated with conscious perception, attention, and binding of sensory features
- The 8-state cycle maps to ~25ms per state — within the known temporal precision of thalamocortical loops
- Each cycle produces one "cognitive moment" — a complete perception→query→evaluate→act loop

## The 8-State Cycle

```
                     ┌──────────────────────────┐
                     │     SELF_REFERENCE (7)    │
                     │  Who → Who (recursive)    │
                     │  Residual stream update   │
                     └────────────┬─────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         │                        │                        │
         ▼                        ▼                        ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   IDLE (0)      │    │   PERCEIVE (1)   │    │   QUERY (2)     │
│   System rest   │───▶│   What/Where     │───▶│   Which?         │
│   Wait for      │    │   Occipital +    │    │   Thalamus +     │
│   input         │    │   Parietal +     │    │   Temporal       │
│                 │    │   Brainstem      │    │   (memory)       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                      │
         ┌────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ CANDIDATE_GEN(3)│    │   GATE (4)       │    │   SETTLE (5)    │
│   When/Why?     │───▶│   Constraint     │───▶│   How? (plan)   │
│   Limbic +      │    │   check          │    │   Frontal +     │
│   Temporal      │    │   Thalamus doubt │    │   Cerebellar    │
│   (episodic)    │    │   + Frontal      │    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                      │
                                                      ▼
                                             ┌─────────────────┐
                                             │   EMIT (6)       │
                                             │   How? (exec)    │
                                             │   MotorBus +     │
                                             │   DPM head       │
                                             └─────────────────┘
```

### State Details

| # | State | Interrogative | Active Compartments | Action |
|---|---|---|---|---|
| 0 | IDLE | — | Occipital (baseline) | System at rest; awaiting input or self-reference trigger |
| 1 | PERCEIVE | What, Where | Occipital, Parietal, Brainstem | Token embedding + spatial/positional encoding + arousal |
| 2 | QUERY | Which? | Thalamus, Temporal | Domain identification, memory retrieval for context |
| 3 | CANDIDATE_GEN | When, Why? | Limbic, Temporal | Episodic recall, valence/arousal/urgency computation |
| 4 | GATE | Constraint check | Thalamus, Frontal | Doubt evaluation, conflict detection, trust gating |
| 5 | SETTLE | How? (planning) | Frontal, Cerebellar | Route planning, connectome-gated attention, refinement |
| 6 | EMIT | How? (execution) | MotorBus, DPM head | Output token sampling, mode selection (D/P/M) |
| 7 | SELF_REFERENCE | Who → Who | Occipital, Residual | Recursive feedback: update identity from output, check self-consistency |

## EMA Signal Tracking

The bus maintains exponential moving averages of three key signals:

| Signal | Initial | Source | Meaning |
|---|---|---|---|
| **doubt** | 0.5 | ThalamicRelay.compute_doubt() | Uncertainty about current domain understanding |
| **salience** | 0.5 | ParietalExpert attention weights | Importance/relevance of current input |
| **conflict** | 0.0 | FrontalRouter connectome mismatch | Tension between habitual and planned routes |

Update rule: `signal_new = (1 - α) × signal_old + α × signal_current` where α = 0.15 (default).

## Coaching Signal Emission

After each cycle, the bus emits coaching signals via the journal:

```python
@dataclass
class CoachingSignal:
    signal_id: str
    target_token_idx: int
    compartment: CompartmentID
    grade: GateGrade          # GREEN, YELLOW, RED
    attribution: Optional[str]  # e.g., "ADJ_ORDER:color_before_size"
    exit_code: Optional[int]
    timestamp: str
```

- **GREEN:** No issues. Reinforce current patterns.
- **YELLOW:** Variance detected. Apply targeted fix with attribution.
- **RED:** Axiomatic failure. Create PTSD gap for resolution.

## Developmental Staging

The bus manages compartment activation by curriculum level:

```python
def develop_to_level(self, level: int):
    level_unlocks = {
        1: [CompartmentID.FRONTAL, CompartmentID.PARIETAL],
        2: [CompartmentID.TEMPORAL, CompartmentID.LIMBIC],
        3: [CompartmentID.CEREBELLAR],
    }
    for lvl in range(self.current_level + 1, level + 1):
        for comp in level_unlocks.get(lvl, []):
            self.active_compartments[comp] = True
            self._emit_event("development_unlock", comp.value, comp)
    self.current_level = level
```

## Fast Balance Loop (200 Hz)

The cerebellar balance loop runs at 200 Hz (5× the main cycle), providing rapid motor correction:

```python
def fast_balance_loop(self, vestibular_input, proprio_input):
    """Called externally at 200 Hz. Produces motor correction."""
    if not self.active_compartments.get(CompartmentID.CEREBELLAR, False):
        return None
    correction = (vestibular_input * 0.6 + proprio_input * 0.4).mean()
    correction = torch.clamp(correction, -0.1, 0.1)
    self.balance_correction = correction
    return correction
```

## Domain-Specific Constants

Per-domain constants are loaded from `domain_constants.json` (derived from gate_index.json):

```python
@dataclass
class DomainConstants:
    gate: GateGrade
    doubt_baseline: float       # Base doubt level for this domain
    salience_baseline: float    # Base salience level
    conflict_threshold: float   # Threshold for conflict detection
    balance_required: bool      # Whether vestibular balance applies
```

When the domain changes (via Level1Resolver), doubt/salience baselines are reset to the domain defaults.

## Journal Integration

Every state transition and signal emission is captured:

```python
def _emit_event(self, signal_type: str, value: Any, compartment: CompartmentID):
    event = {
        "state": self.state.value,
        "signal_type": signal_type,
        "value": str(value),
        "compartment": compartment.value,
        "step": self.step,
        "domain": self.current_domain
    }
    self.journal.capture(
        token_type="bus_event",
        content=json.dumps(event),
        tags=[self.state.value, signal_type, compartment.value],
        metadata={"step": self.step, "domain": self.current_domain}
    )
```

This provides full audit trail: every token's path through the bus can be reconstructed from the journal.
