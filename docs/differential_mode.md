# Differential Mode — Predictive Coding in the Forward Pass

## Overview

Differential mode implements **predictive coding** during the HUM-GPT forward pass. Instead of processing each token as an isolated event, the model maintains a *prior belief state* per compartment and computes *prediction error* (surprise) between what was expected and what was observed. This surprise signal gates encoding strength, updates trust, and drives the consolidation curriculum.

## Biological Inspiration

Biological systems use **apical dendritic amplification** and **neuromodulatory signals** to gate learning based on novelty and contextual prediction error. Only high-error inputs (novel events relative to the schema) are encoded in detail by the hippocampal equivalent, preventing redundant storage and accelerating learning. This is the core mechanism behind:

- **Infantile amnesia:** Early experiences not encoded because the hippocampal indexing system isn't mature
- **Flashbulb memories:** High-surprise events get one-shot encoding
- **Schema-consistent forgetting:** Routine events that match existing schemas are not stored as distinct episodes

## Architecture

### Components

```
┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│  PriorStore  │────▶│  SurpriseTracker  │────▶│ TrustUpdater │
│  (belief)    │     │  |current−prior|  │     │  (EMA)       │
└──────────────┘     └──────────────────┘     └──────────────┘
        │                     │                       │
        │                     ▼                       ▼
        │            ┌──────────────────┐    ┌──────────────┐
        └───────────▶│  Forward Pass     │◀───│ Trust Vector │
                     │  (gated by trust) │    │  per Expert  │
                     └──────────────────┘    └──────────────┘
```

### 1. PriorStore

Maintains a belief state buffer per compartment. The prior represents "what the model expects to see" based on its current schemas.

```python
class PriorStore:
    def store(self, hidden_states: torch.Tensor, compartment: CompartmentID):
        """Store current hidden state as future prior."""

    def retrieve(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Retrieve prior belief for this batch context."""
```

### 2. SurpriseTracker

Computes prediction error as the absolute difference between prior belief and current observation:

$$\text{surprise} = |h_{\text{current}} - h_{\text{prior}}|$$

High surprise indicates novel input that doesn't match existing schemas — candidate for detailed encoding. Low surprise indicates routine input — can be processed shallowly.

```python
class SurpriseTracker:
    def compute(self, current_hidden: torch.Tensor, prior_hidden: torch.Tensor) -> torch.Tensor:
        """surprise = |current − prior|"""
        return torch.abs(current_hidden - prior_hidden)
```

### 3. TrustUpdater

Updates an EMA trust value per compartment based on surprise:

$$\text{trust}_c^{(t+1)} = (1 - \beta) \cdot \text{trust}_c^{(t)} + \beta \cdot (1 - \text{surprise}_c)$$

Where β is the trust learning rate. Compartments with consistently low surprise (good predictions) gain trust. High-surprise compartments lose trust and their outputs are weighted lower.

```python
class TrustUpdater:
    def update(self, surprise: torch.Tensor, confidence_mask: torch.Tensor):
        """EMA update per compartment: higher surprise → lower trust."""

    def get_trust_vector(self) -> torch.Tensor:
        """Return current trust per compartment."""
```

## Integration with Trust-Gated Engine

The trust engine's D/P/M assertions are supplemented by differential surprise:

- **Deterministic (A_D):** Does the input match a known axiom? (binary)
- **Probabilistic (A_P):** Is the confidence high AND surprise low? (continuous → thresholded)
- **Morphological (A_M):** Does the shape match? (binary)

High surprise → lower probabilistic assertion score → trust decays → token gets YELLOW or RED status → restricted routing.

## Sleep Phase Interaction

During sleep/replay phases, the differential system works in reverse:

1. **Replay batch sampled** from episodic store, weighted by original surprise
2. **Prior retrieved** from cortical model's current schemas
3. **Surprise recomputed** — has the schema learned to predict this pattern?
4. **If surprise decreased:** Consolidation successful — schema now covers this episode
5. **If surprise remains high:** Pattern needs more replay or represents genuine outlier

This provides a **convergence metric** for the consolidation loop.

## Curriculum Integration

Differential mode is tied to curriculum advancement:

| Level | Differential Behavior |
|---|---|
| L0-L1 | Differential mode OFF — building primitives, no prior exists |
| L2 | Surprise tracking ON — episodic storage gated by surprise |
| L3 | Prior store active — REM replay uses surprise-weighted sampling |
| L4-L5 | Full differential mode — trust updates, NREM schema extraction, surprise convergence tracked |

## Configuration

```python
@dataclass
class DifferentialConfig:
    enabled: bool = True
    surprise_threshold: float = 0.3      # Above this = "surprising"
    trust_ema_beta: float = 0.1           # Trust update rate
    prior_update_beta: float = 0.05       # Prior update rate
    surprise_weighted_replay: bool = True # Weight replay sampling by surprise
    min_surprise_for_storage: float = 0.2 # Don't store low-surprise events
```

## Relationship to Conventional Training

In conventional training, every token contributes equally to the loss. In differential mode:

- **Low-surprise tokens:** Processed shallowly, contribute less to replay buffer, don't trigger trust updates
- **High-surprise tokens:** Encoded in detail by TemporalExpert, trigger trust recalibration, prioritized in replay
- **This is efficient:** The system allocates computation proportional to information content, exactly as biological systems do

## Evaluation Metrics

- **Surprise correlation with actual errors:** Does high differential surprise predict tokens where the model would make mistakes?
- **Trust convergence:** Do compartment trust values stabilize over a curriculum level?
- **Storage efficiency:** What fraction of tokens are stored in the episodic buffer? (Should be low — only surprising ones)
- **Replay surprise decay:** Does replay cause surprise to decrease, indicating successful consolidation?
