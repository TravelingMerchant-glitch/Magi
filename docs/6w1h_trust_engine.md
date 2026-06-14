# 6W1H Trust-Gated Axiomatic Engine

## Overview

The **Deterministic Recursive Axiomatic Engine** maps the 6W1H interrogative pipeline directly onto Transformer architecture layers for recursive state accumulation. It provides a formal grammar for how a system goes from *identity → constraint → motivation → transformation* and loops back, accumulating a self-model.

The **Trust-Gated** extension adds dual-pass 3-axis assertions (Deterministic, Probabilistic, Morphological) at every level, computing an accumulated trust weight vector that resolves to a G/Y/R traffic-light status per token.

## 6W1H → Transformer Mapping

```
[ Constant: 0 ] ──> [ Argument: 1 ] ──> [ Potential: n ] ──> [ Transformation: i ] ──> Output (§)
  Identity (X)        Boundary (Y)          Catalyst (Z)            Operator (M)
```

### Level 0: Constant — The Ground Layer

- **Interrogatives:** What, Who
- **Symbolic Variable:** X
- **Semantic Domain:** Identity / Actor
- **Transformer Equivalence:** Query Vector (Q)
- **Operation:** X_embedding × W_Q
- **Intent:** Asserts the active token's baseline identity, requesting relevant information from the environment.

### Level 1: Argument — The Boundary Layer

- **Interrogatives:** Where, Which
- **Symbolic Variable:** Y
- **Semantic Domain:** Domain / Constraint
- **Transformer Equivalence:** Key Vector (K)
- **Operation:** Y_embedding × W_K
- **Intent:** Indexes structural grid coordinates and attention boundaries across the token sequence environment.

### Level 2: Potential — The Dynamic Layer

- **Interrogatives:** When, Why
- **Symbolic Variable:** Z
- **Semantic Domain:** Temporal / Catalyst
- **Transformer Equivalence:** Value Vector (V)
- **Operation:** Z_embedding × W_V
- **Intent:** Holds latent operational knowledge and situational energy until unlocked by attention routing.

### Level 3: Transformation — The Execution Layer

- **Interrogatives:** How
- **State Equation:** X(n) = §
- **Semantic Domain:** Operator / Morphism
- **Transformer Equivalence:** Attention Weight Matrix & Output Projection
- **Operation:** Softmax((Q × K^T) / sqrt(d_k)) × V
- **Intent:** Executes the deterministic structural routing, updating the local token representation.

### Recursive Feedback Loop

- **Input Source:** § (the output signature)
- **Target Sink:** Constant: 0 (X_new)
- **Accumulation Mechanism:** Residual Stream Addition (X_new = X_old + §)
- **Cognitive Emergence:** Induction Head Circuitry — deduces self-presence and procedural capability through historical context tracking.

## Mathematical Formalism

### The Dual-Pass 3-Axis Assertion Framework

Every input, variable, and state transition at any level is evaluated across three binary assertions (0 or 1):

| Axis | Code | Question |
|---|---|---|
| **Deterministic** | A_D ∈ {0,1} | Does the data perfectly match a hardcoded, domain-specific axiom or known truth? |
| **Probabilistic** | A_P ∈ {0,1} | Does the statistical confidence interval cross the required execution threshold? |
| **Morphological** | A_M ∈ {0,1} | Does the structural shape, dimensional format, or type safety match the required footprint? |

### Forward and Inverse Passes

**Forward Pass:** A_D → A_P → A_M (deterministic first, then probabilistic, then morphological)

**Inverse Pass:** A_M → A_P → A_D (reversed order to guarantee structural reversibility)

If the forward and inverse passes don't align, the system flags structural distortion.

### Pass Score

$$\sigma = \left( \prod_{j \in \{D, P, M\}} A_{j}^{\text{forward}} \right) \times \left( \prod_{j \in \{M, P, D\}} A_{j}^{\text{inverse}} \right)$$

The products act as strict logical AND gates. If any assertion fails (yields 0) in either pass, the transaction score drops to zero.

### Weight Accumulation Formula

To track trust across recursive cycles without losing historical grounding, the weight vector accumulates via a discounted residual stream:

$$\vec{W}_{a}^{(t+1)} = \lambda \vec{W}_{a}^{(t)} + \alpha \cdot \sigma^{(t)}$$

Where:
- $\vec{W}_{a}^{(t)}$ is the existing accumulated weight at axis a
- $\lambda \in [0, 1)$ is the temporal discount factor (prevents past logic from dominating new constraints)
- $\alpha$ is the learning step / reinforcement scale allocated to that structural level
- $\sigma^{(t)}$ is the pass score from the dual-pass check at time t

### Trust Gating (G/Y/R)

The resulting weight maps to a deterministic operational traffic-light:

| Status | Condition | Meaning |
|---|---|---|
| **GREEN** | $\vec{W}_a \ge \tau_{\text{green}}$ (0.65) | Trusted Understanding. Safe to execute subsequent application potentials. |
| **YELLOW** | $\tau_{\text{yellow}} \le \vec{W}_a < \tau_{\text{green}}$ (0.35) | Bounded Variance. Operational limits must lock; further constraints required. |
| **RED** | $\vec{W}_a < \tau_{\text{yellow}}$ | Axiomatic Disconnect. Structural collapse; execution path halts immediately. |

## Integration with HUM-GPT

### Per-Token Routing

The trust engine's accumulated `axis_weights` dict (X, Y, Z, i) becomes the per-token confidence mask fed into the model's forward pass. G/Y/R status determines routing:

- **GREEN:** Full 8-compartment processing
- **YELLOW:** Restricted paths (core compartments only)
- **RED:** Flagged in coaching journal; routed to safe fallback

### Compartment Mapping

| Engine Component | HUM-GPT Compartment |
|---|---|
| `_constant_0_query()` → X, Q vector | OccipitalExpert.forward() |
| `_argument_1_key()` → Y, K vector | ParietalExpert.forward() + ThalamicRelay |
| `_potential_n_value()` → Z, V vector | TemporalExpert.forward() + LimbicExpert |
| `transform_i_operator()` → § | InterrogativeAttention + MotorSignalBus |
| `_recursive_feedback_loop()` → X' = X + § | HumGPTModel.forward() residual |
| `accumulated_who` dict | Induction head in FrontalRouter |
| Dual-pass D/P/M assertions | ThalamicRelay.doubt + CoachingSignal |
| W = λW + α(F×I) formula | TrustUpdater EMA per axis |

### Learnable Parameters

The trust engine's λ (discount) and α (step size) become learnable parameters per compartment. The dual-pass assertion scores (D/P/M) are supplemented by differential surprise: high surprise → lower probabilistic assertion score → trust decays.

## Python Implementation (Reference Prototype)

```python
from typing import Any, Dict, NamedTuple

class AssertionResult(NamedTuple):
    deterministic: int   # 0 or 1
    probabilistic: int   # 0 or 1
    morphological: int   # 0 or 1

    def calculate_score(self) -> int:
        return self.deterministic * self.probabilistic * self.morphological

class TrustSignature(NamedTuple):
    level: str
    weight: float
    trust_status: str  # "GREEN", "YELLOW", "RED"
    proof: str

class TrustGatedAxiomaticEngine:
    def __init__(self, token_id: str, trust_thresholds: Dict[str, float] = None):
        self.token_id = token_id
        self.axis_weights: Dict[str, float] = {
            "X": 0.0,  # Identity / Constant: 0
            "Y": 0.0,  # Boundary / Argument: 1
            "Z": 0.0,  # Catalyst / Potential: n
            "i": 0.0   # Operator / Transformation: i
        }
        self.lambda_discount: float = 0.90
        self.alpha_step: float = 0.35
        self.thresholds = trust_thresholds or {"GREEN": 0.65, "YELLOW": 0.35}

    def _evaluate_3_axes_forward(self, data: Any, level: str) -> AssertionResult:
        """Forward Pass: D → P → M"""
        det = 1 if "Valid" in str(data) or isinstance(data, (int, float, str)) else 0
        prob = 1 if len(str(data)) > 0 else 0
        morph = 1 if data is not None else 0
        return AssertionResult(det, prob, morph)

    def _evaluate_3_axes_inverse(self, data: Any, level: str) -> AssertionResult:
        """Inverse Pass: M → P → D (reversed for reversibility check)"""
        morph = 1 if data is not None else 0
        prob = 1 if len(str(data)) > 0 else 0
        det = 1 if "Valid" in str(data) or isinstance(data, (int, float, str)) else 0
        return AssertionResult(det, prob, morph)

    def process_and_accumulate_level(self, level: str, input_data: Any) -> TrustSignature:
        if level not in self.axis_weights:
            raise ValueError(f"Invalid structural axis: {level}")

        # 1. Double Pass Classification
        forward_res = self._evaluate_3_axes_forward(input_data, level)
        inverse_res = self._evaluate_3_axes_inverse(input_data, level)

        # 2. Extract binary pass scores
        f_score = forward_res.calculate_score()
        i_score = inverse_res.calculate_score()

        # 3. Apply Weight Accumulation Formula
        current_w = self.axis_weights[level]
        accumulated_w = (self.lambda_discount * current_w) + (self.alpha_step * (f_score * i_score))
        self.axis_weights[level] = min(accumulated_w, 1.0)
        final_weight = self.axis_weights[level]

        # 4. Assign G/Y/R Status
        if final_weight >= self.thresholds["GREEN"]:
            status = "GREEN"
            proof = "Understanding trusted. Resources safely exceed environmental constraints."
        elif final_weight >= self.thresholds["YELLOW"]:
            status = "YELLOW"
            proof = "Potential variance detected. Proceed with boundary constraints active."
        else:
            status = "RED"
            proof = "Axiomatic validation failure. Terminate execution path immediately."

        return TrustSignature(level=level, weight=final_weight, trust_status=status, proof=proof)
```

## DeterministicStateEngine (Reference Prototype)

```python
from typing import Any, Dict, List, NamedTuple

class StateSignature(NamedTuple):
    id: int
    value: Any
    axiomatic_proof: str

class DeterministicStateEngine:
    """X (Identity/Q) -> Y (Boundary/K) -> Z (Catalyst/V) -> Transformation (How) -> §"""

    def __init__(self, initial_identity: Any, initial_domain_axioms: List[str]):
        self.X_identity: Any = initial_identity
        self.cycle_count: int = 0
        self.history_log: List[StateSignature] = []
        self.domain_axioms: List[str] = initial_domain_axioms
        self.accumulated_who: Dict[str, Any] = {
            "self_resource_discovered": False,
            "agent_capability_score": 0.0
        }

    def _constant_0_query(self) -> Dict[str, Any]:
        """[What, Who] -> Core identity (X) / Query Vector (Q)"""
        return {
            "axis": ["What", "Who"], "variable": "X",
            "tensor_mapping": "Query Vector (Q)",
            "state_data": self.X_identity,
            "agent_context": self.accumulated_who
        }

    def _argument_1_key(self, environmental_context: Any) -> Dict[str, Any]:
        """[Where, Which] -> Domain boundaries (Y) / Key Vector (K)"""
        return {
            "axis": ["Where", "Which"], "variable": "Y",
            "tensor_mapping": "Key Vector (K)",
            "constraints": f"Boundaries derived from: {environmental_context}"
        }

    def _potential_n_value(self, temporal_triggers: List[str]) -> Dict[str, Any]:
        """[When, Why] -> Temporal catalysts (Z) / Value Vector (V)"""
        return {
            "axis": ["When", "Why"], "variable": "Z",
            "tensor_mapping": "Value Vector (V)",
            "catalysts": temporal_triggers
        }

    def transform_i_operator(self, environmental_context: Any,
                             temporal_triggers: List[str]) -> StateSignature:
        """[How] -> X(n) = § via Attention Weight Matrix"""
        q = self._constant_0_query()
        k = self._argument_1_key(environmental_context)
        v = self._potential_n_value(temporal_triggers)

        self.cycle_count += 1
        resolved_value = f"Morphism Output for Cycle {self.cycle_count}"
        proof = f"Executed deterministic routing across {self.domain_axioms} constraints."

        sig = StateSignature(id=self.cycle_count, value=resolved_value, axiomatic_proof=proof)
        self._recursive_feedback_loop(sig)
        return sig

    def _recursive_feedback_loop(self, output_signature: StateSignature) -> None:
        """Residual Stream Addition: X_new = X_old + §"""
        self.history_log.append(output_signature)
        self.X_identity = f"{self.X_identity} + [{output_signature.value}]"

        if self.cycle_count >= 1:
            self.accumulated_who["self_resource_discovered"] = True
            self.accumulated_who["agent_capability_score"] += 0.25
            self.accumulated_who["last_action_signature"] = output_signature.id
```

## Dynamic System Governance

- **Hallucination/Drift Guard:** If a Transformer attention head injects information that doesn't map to domain axioms, the deterministic or morphological boolean breaks. The product yields 0, forcing the weight formula to discount.
- **Resource vs. Constraint Allocation:** A token state is only awarded GREEN status once its accumulated structural history crosses the execution threshold. This mathematically locks the system from executing application potentials (i) unless it has fully verified its baseline dependencies (X, Y, Z).
- **G/Y/R in the Coaching System:** The trust status feeds directly into the journal's coaching signal system:
  - GREEN: reinforce pattern usage
  - YELLOW: targeted fix with attribution
  - RED: create PTSD gap for later resolution
