"""
Cognitive Signal Bus — 40 Hz inference cycle orchestrator (standalone).

**Variant:** Standalone signal bus with 8 inference-cycle states, EMA tracking,
coaching signal emission, and developmental stage management. Works without any
ML components — the compartment expert classes are defined but not required.

Architecture:
  - 8 InferenceCycleState values (IDLE → PERCEIVE → QUERY → CANDIDATE_GEN →
    GATE → SETTLE → EMIT → SELF_REFERENCE)
  - 8 CompartmentIDs (Occipital, Brainstem, Thalamus, Frontal, Parietal,
    Temporal, Limbic, Cerebellar, Motor_Bus)
  - EMA tracking of doubt, salience, and conflict
  - DomainConstants per taxonomy domain (gate color, doubt baseline, etc.)
  - Fast balance loop (200 Hz) for vestibular/proprioceptive correction
  - Developmental level unlocking

The bus runs with or without torch. If torch is available, the compartment
experts can be instantiated for full ML inference. Without torch, the bus
operates as a pure orchestration/simulation layer.

Lineage: legacy/src_001/magi/dictgen/cognitive_signal_bus.py (2025-05)
Use case: System integration testing, coaching signal verification,
         state transition validation, orchestrator prototyping.
Parameters: N/A (orchestrator — no learned parameters without torch)
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH = True
except ImportError:
    _TORCH = False


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Enums and Dataclasses
# ═══════════════════════════════════════════════════════════════════════════════


class InferenceCycleState(Enum):
    """Eight states of the 40 Hz inference cycle."""

    IDLE = "state_0_idle"
    PERCEIVE = "state_1_perceive"
    QUERY = "state_2_query"
    CANDIDATE_GEN = "state_3_candidate_gen"
    GATE = "state_4_gate"
    SETTLE = "state_5_settle"
    EMIT = "state_6_emit"
    SELF_REFERENCE = "state_7_self_reference"


class CompartmentID(Enum):
    OCCIPITAL = "Occipital"
    BRAINSTEM = "Brainstem"
    THALAMUS = "Thalamus"
    FRONTAL = "Frontal"
    PARIETAL = "Parietal"
    TEMPORAL = "Temporal"
    LIMBIC = "Limbic"
    CEREBELLAR = "Cerebellar"
    MOTOR_BUS = "Motor_Bus"


class GateGrade(Enum):
    GREEN = "green"
    YELLOW = "yellow"
    RED = "red"


@dataclass
class SignalBusConfig:
    """Configuration for the cognitive signal bus."""

    vocab_size: int = 50000
    embed_dim: int = 256
    hidden_dim: int = 256
    n_heads: int = 4
    max_seq_len: int = 512
    max_patterns: int = 10000
    mag_nodes: int = 48
    dpm_weights: Tuple[float, float, float] = (0.15, 0.85, 0.0)
    cycle_hz: float = 40.0
    ema_alpha: float = 0.15
    grounding_path: str = "config/anatomical_grounding.json"
    domain_constants_path: str = "build/domain_constants.json"


@dataclass
class DomainConstants:
    gate: GateGrade
    doubt_baseline: float
    salience_baseline: float
    conflict_threshold: float
    balance_required: bool = False


@dataclass
class CoachingSignal:
    signal_id: str
    target_token_idx: int
    compartment: CompartmentID
    grade: GateGrade
    attribution: Optional[str] = None
    exit_code: Optional[int] = None
    timestamp: str = ""


@dataclass
class PTGap:
    gap_id: str
    compartment: CompartmentID
    context_hidden: Any  # torch.Tensor when torch available
    context_tokens: List[int]
    created_ts: str
    resolved: bool = False


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Event Log (standalone — no JournalCapture dependency)
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class EventLogEntry:
    state: str
    signal_type: str
    value: str
    compartment: str
    step: int
    domain: Optional[str]
    timestamp: float = field(default_factory=time.time)


class EventLog:
    """Minimal in-memory event log (replaces JournalCapture dependency)."""

    def __init__(self, max_events: int = 10000):
        self.events: List[EventLogEntry] = []
        self.max_events = max_events

    def capture(
        self,
        signal_type: str,
        value: Any,
        compartment: CompartmentID,
        state: InferenceCycleState,
        step: int,
        domain: Optional[str] = None,
    ):
        entry = EventLogEntry(
            state=state.value,
            signal_type=signal_type,
            value=str(value),
            compartment=compartment.value,
            step=step,
            domain=domain,
        )
        self.events.append(entry)
        if len(self.events) > self.max_events:
            self.events = self.events[-self.max_events :]

    def filter_by(
        self,
        signal_type: Optional[str] = None,
        compartment: Optional[CompartmentID] = None,
        state: Optional[InferenceCycleState] = None,
    ) -> List[EventLogEntry]:
        results = self.events
        if signal_type:
            results = [e for e in results if e.signal_type == signal_type]
        if compartment:
            results = [e for e in results if e.compartment == compartment.value]
        if state:
            results = [e for e in results if e.state == state.value]
        return results

    def snapshot(self) -> List[Dict[str, Any]]:
        return [
            {
                "state": e.state,
                "signal_type": e.signal_type,
                "value": e.value,
                "compartment": e.compartment,
                "step": e.step,
                "domain": e.domain,
            }
            for e in self.events
        ]


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Compartment Experts (torch only — defined for full integration)
# ═══════════════════════════════════════════════════════════════════════════════

if _TORCH:

    class OccipitalExpert(nn.Module):
        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.proj = (
                nn.Linear(embed_dim, hidden_dim)
                if embed_dim != hidden_dim
                else nn.Identity()
            )

        def forward(
            self, token_ids: torch.Tensor, cycle_state: InferenceCycleState
        ) -> torch.Tensor:
            return self.proj(self.embedding(token_ids))

    class BrainstemExpert(nn.Module):
        def __init__(self, hidden_dim: int, max_seq_len: int = 512, cycle_hz: float = 40.0):
            super().__init__()
            self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
            self.base_temperature = nn.Parameter(torch.tensor(0.7))
            self.base_dropout = nn.Parameter(torch.tensor(0.1))
            self.cycle_hz = cycle_hz
            self.step = 0
            self.circadian_phase = 0.0

        def forward(
            self, x: torch.Tensor, cycle_state: InferenceCycleState
        ) -> Tuple[torch.Tensor, float, float]:
            B, T, H = x.shape
            positions = torch.arange(T, device=x.device).unsqueeze(0)
            pos_emb = self.pos_embedding(positions)
            temp = torch.sigmoid(self.base_temperature) * 2.0
            drop = torch.sigmoid(self.base_dropout) * 0.5
            self.circadian_phase = (
                self.circadian_phase + 1.0 / (3600 * self.cycle_hz)
            ) % 1.0
            arousal = 0.5 + 0.4 * math.sin(self.circadian_phase * 2 * math.pi)
            return x + pos_emb, temp.item(), arousal

    class ThalamicRelay(nn.Module):
        def __init__(self, hidden_dim: int, n_compartments: int):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.n_compartments = n_compartments
            self.priority_proj = nn.Linear(hidden_dim, n_compartments)
            self.drives = nn.Parameter(torch.ones(n_compartments) * 0.5)

        def compute_doubt(self, token_confidence: float, doubt_baseline: float = 0.5) -> float:
            return 0.7 * doubt_baseline + 0.3 * (1.0 - token_confidence)

        def forward(
            self, compartment_states: Dict[CompartmentID, torch.Tensor]
        ) -> torch.Tensor:
            tensors = []
            for comp in CompartmentID:
                if comp in compartment_states and comp != CompartmentID.MOTOR_BUS:
                    rep = compartment_states[comp].mean(dim=1)  # [B, H]
                    tensors.append(rep)  # [B, H]
            if not tensors:
                return torch.ones(1, device=self.drives.device)
            # Stack: [B, H, n_active]
            stacked = torch.stack(tensors, dim=-1)  # [B, H, n_active]
            # Average over batch and project: use global pooled representation
            pooled = stacked.mean(dim=0).mean(dim=-1)  # [H]
            # Project to n_compartments and take only the first n_active
            n_active = len(tensors)
            priorities = torch.sigmoid(
                self.priority_proj(pooled)[:n_active] + self.drives[:n_active]
            )
            return priorities

    class FrontalRouter(nn.Module):
        def __init__(
            self, hidden_dim: int, n_heads: int, n_compartments: int, dropout: float = 0.1
        ):
            super().__init__()
            self.n_compartments = n_compartments
            self.connectome = nn.Parameter(
                torch.randn(n_compartments, n_compartments) * 0.01
            )
            self.attn = nn.MultiheadAttention(
                hidden_dim, n_heads, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def get_effective_connectivity(self) -> torch.Tensor:
            return torch.sigmoid(self.connectome)

        def forward(
            self,
            compartment_states: Dict[CompartmentID, torch.Tensor],
            query_compartment: CompartmentID,
        ) -> torch.Tensor:
            effective = self.get_effective_connectivity()
            comp_list = [
                c
                for c in CompartmentID
                if c in compartment_states and c != CompartmentID.MOTOR_BUS
            ]
            if not comp_list or query_compartment not in compartment_states:
                return compartment_states.get(
                    query_compartment,
                    torch.zeros(
                        1, 1, self.attn.embed_dim, device=self.connectome.device
                    ),
                )
            q_idx = (
                comp_list.index(query_compartment)
                if query_compartment in comp_list
                else 0
            )
            kv = torch.stack(
                [compartment_states[c].mean(dim=1) for c in comp_list], dim=1
            )
            q = compartment_states[query_compartment].mean(dim=1).unsqueeze(1)
            conn_mask = effective[q_idx, : len(comp_list)]
            key_mask = (conn_mask < 0.2).unsqueeze(0)
            out, _ = self.attn(q, kv, kv, key_padding_mask=key_mask)
            return self.norm(q + out)

    class ParietalExpert(nn.Module):
        def __init__(
            self, hidden_dim: int, n_heads: int, mag_nodes: int, dropout: float = 0.1
        ):
            super().__init__()
            self.mag_embeddings = nn.Parameter(
                torch.randn(mag_nodes, hidden_dim) * 0.02
            )
            self.attn = nn.MultiheadAttention(
                hidden_dim, n_heads, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T, H = x.shape
            mag = self.mag_embeddings.unsqueeze(0).expand(B, -1, -1)
            out, attn_weights = self.attn(x, mag, mag)
            return self.norm(x + out), attn_weights

    class TemporalExpert(nn.Module):
        def __init__(self, hidden_dim: int, max_patterns: int = 10000):
            super().__init__()
            self.hidden_dim = hidden_dim
            self.max_patterns = max_patterns
            self.register_buffer(
                "pattern_keys", torch.randn(max_patterns, hidden_dim) * 0.01
            )
            self.register_buffer(
                "pattern_values", torch.randn(max_patterns, hidden_dim) * 0.01
            )
            self.register_buffer("pattern_usage", torch.zeros(max_patterns))
            self.next_idx = 0
            self.query_proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

        def store(self, key: torch.Tensor, value: torch.Tensor):
            with torch.no_grad():
                idx = self.next_idx % self.max_patterns
                self.pattern_keys[idx] = key.detach()
                self.pattern_values[idx] = value.detach()
                self.pattern_usage[idx] += 1
                self.next_idx += 1

        def retrieve(
            self, query: torch.Tensor, top_k: int = 5
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            q = self.query_proj(query)
            scores = F.cosine_similarity(
                q.unsqueeze(1), self.pattern_keys.unsqueeze(0), dim=-1
            )
            topk_scores, topk_idx = torch.topk(
                scores, min(top_k, self.max_patterns), dim=-1
            )
            retrieved = self.pattern_values[topk_idx]
            return retrieved, topk_scores

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T, H = x.shape
            query = x[:, -1, :]
            retrieved, scores = self.retrieve(query)
            memory = retrieved.mean(dim=1).unsqueeze(1).expand(-1, T, -1)
            return self.norm(x + memory * 0.1), scores

    class LimbicExpert(nn.Module):
        def __init__(self, hidden_dim: int):
            super().__init__()
            self.value_proj = nn.Linear(hidden_dim, 3)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            rep = x.mean(dim=1) if x.dim() == 3 else x
            vau = torch.sigmoid(self.value_proj(rep))
            return {
                "valence": vau[:, 0],
                "arousal": vau[:, 1],
                "urgency": vau[:, 2],
            }

    class CerebellarExpert(nn.Module):
        def __init__(self, hidden_dim: int):
            super().__init__()
            self.refine = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            return self.norm(x + self.refine(x))

    class MotorSignalBus(nn.Module):
        def __init__(self, hidden_dim: int, n_compartments: int):
            super().__init__()
            self.hidden_dim = hidden_dim
            # Use a fixed-size projection on the mean-pooled representation
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.balance_correction = None

        def forward(
            self,
            compartment_outputs: Dict[CompartmentID, torch.Tensor],
            priorities: torch.Tensor,
            limbic_signals: Dict[str, torch.Tensor],
        ) -> torch.Tensor:
            tensors = []
            for comp in CompartmentID:
                if comp in compartment_outputs and comp != CompartmentID.MOTOR_BUS:
                    rep = compartment_outputs[comp].mean(dim=1)  # [B, H]
                    tensors.append(rep)
            if not tensors:
                raise ValueError("No compartment outputs")
            # Stack and mean: [B, H, n_active] → [B, H]
            stacked = torch.stack(tensors, dim=-1)  # [B, H, n_active]
            fused = self.fusion(stacked.mean(dim=-1))  # [B, H]
            if "urgency" in limbic_signals:
                fused = fused * (
                    1.0 + limbic_signals["urgency"].unsqueeze(-1) * 0.1
                )
            if self.balance_correction is not None:
                fused = fused + self.balance_correction
            return self.norm(fused)

    class DPMOutputHead(nn.Module):
        def __init__(
            self,
            hidden_dim: int,
            vocab_size: int,
            dpm_weights: Tuple[float, float, float] = (0.15, 0.85, 0.0),
        ):
            super().__init__()
            self.output_proj = nn.Linear(hidden_dim, vocab_size, bias=False)
            self.mode_classifier = nn.Linear(hidden_dim, 3)
            self.register_buffer(
                "dpm_weights", torch.tensor(dpm_weights, dtype=torch.float)
            )

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if x.dim() == 3:
                x = x[:, -1, :]
            logits = self.output_proj(x)
            mode_logits = self.mode_classifier(x) + torch.log(
                self.dpm_weights.unsqueeze(0) + 1e-8
            )
            mode_probs = F.softmax(mode_logits, dim=-1)
            return logits, mode_probs

        def sample(
            self,
            x: torch.Tensor,
            temperature: float = 1.0,
            top_k: int = 50,
            top_p: float = 0.9,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            logits, mode_probs = self.forward(x)
            B = logits.shape[0]
            mode_sample = torch.multinomial(mode_probs, num_samples=1).squeeze(-1)
            tokens = torch.zeros(B, 1, dtype=torch.long, device=x.device)
            for i in range(B):
                if mode_sample[i] == 0:
                    tokens[i] = logits[i].argmax(dim=-1, keepdim=True)
                else:
                    t_logits = logits[i] / temperature
                    tk_vals, _ = torch.topk(t_logits, top_k)
                    t_logits[t_logits < tk_vals[-1]] = -float("inf")
                    sorted_l, sorted_i = torch.sort(t_logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    remove = cum > top_p
                    remove[0] = False
                    t_logits[sorted_i[remove]] = -float("inf")
                    probs = F.softmax(t_logits, dim=-1)
                    tokens[i] = torch.multinomial(probs, num_samples=1)
            return tokens, mode_sample


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Cognitive Signal Bus (Orchestrator)
# ═══════════════════════════════════════════════════════════════════════════════


class CognitiveSignalBus:
    """
    40 Hz inference cycle orchestrator.

    Runs with or without torch. Without torch, operates as a pure
    orchestration/simulation layer with numpy-based state tracking.
    """

    Config = SignalBusConfig

    def __init__(self, config: Optional[SignalBusConfig] = None):
        self.config = config or SignalBusConfig()
        self.event_log = EventLog()

        self.state = InferenceCycleState.IDLE
        self.step = 0
        self.doubt = 0.5
        self.salience = 0.5
        self.conflict = 0.0
        self.alpha = self.config.ema_alpha

        # Domain state
        self.grounding: Dict = self._load_grounding()
        self.domain_constants: Dict[str, DomainConstants] = (
            self._load_domain_constants()
        )
        self.current_domain: Optional[str] = None
        self.mag_saturation = 0.0

        # Build compartments if torch available
        self.compartments: Dict[CompartmentID, Any] = {}
        self.output_head = None
        if _TORCH:
            cfg = self.config
            self.compartments = {
                CompartmentID.OCCIPITAL: OccipitalExpert(
                    cfg.vocab_size, cfg.embed_dim, cfg.hidden_dim
                ),
                CompartmentID.BRAINSTEM: BrainstemExpert(
                    cfg.hidden_dim, cfg.max_seq_len, cfg.cycle_hz
                ),
                CompartmentID.THALAMUS: ThalamicRelay(cfg.hidden_dim, 8),
                CompartmentID.FRONTAL: FrontalRouter(
                    cfg.hidden_dim, cfg.n_heads, 8, 0.1
                ),
                CompartmentID.PARIETAL: ParietalExpert(
                    cfg.hidden_dim, cfg.n_heads, cfg.mag_nodes, 0.1
                ),
                CompartmentID.TEMPORAL: TemporalExpert(
                    cfg.hidden_dim, cfg.max_patterns
                ),
                CompartmentID.LIMBIC: LimbicExpert(cfg.hidden_dim),
                CompartmentID.CEREBELLAR: CerebellarExpert(cfg.hidden_dim),
                CompartmentID.MOTOR_BUS: MotorSignalBus(cfg.hidden_dim, 8),
            }
            self.output_head = DPMOutputHead(
                cfg.hidden_dim, cfg.vocab_size, cfg.dpm_weights
            )

        # Development state
        self.active_compartments = {
            CompartmentID.OCCIPITAL: True,
            CompartmentID.BRAINSTEM: True,
            CompartmentID.THALAMUS: True,
            CompartmentID.FRONTAL: False,
            CompartmentID.PARIETAL: False,
            CompartmentID.TEMPORAL: False,
            CompartmentID.LIMBIC: False,
            CompartmentID.CEREBELLAR: False,
            CompartmentID.MOTOR_BUS: True,
        }
        self.current_level = 0
        self.ptsd_gaps: List[PTGap] = []

        # Fast balance loop state
        self.balance_correction: Optional[Any] = None

    def _load_grounding(self) -> Dict:
        try:
            with open(self.config.grounding_path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _load_domain_constants(self) -> Dict[str, DomainConstants]:
        try:
            with open(self.config.domain_constants_path) as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

        constants = {}
        for domain, cfg in data.items():
            constants[domain] = DomainConstants(
                gate=GateGrade(cfg.get("gate_default", "green")),
                doubt_baseline=cfg.get("doubt_baseline", 0.5),
                salience_baseline=cfg.get("salience_baseline", 0.5),
                conflict_threshold=cfg.get("conflict_threshold", 0.5),
                balance_required=cfg.get("balance_required", False),
            )
        return constants

    def _emit_event(self, signal_type: str, value: Any, compartment: CompartmentID):
        self.event_log.capture(
            signal_type=signal_type,
            value=str(value),
            compartment=compartment,
            state=self.state,
            step=self.step,
            domain=self.current_domain,
        )

    def _ema_update(self, current: float, new: float) -> float:
        return (1 - self.alpha) * current + self.alpha * new

    def set_domain(self, domain: str) -> None:
        self.current_domain = domain
        if domain in self.domain_constants:
            dc = self.domain_constants[domain]
            self.doubt = dc.doubt_baseline
            self.salience = dc.salience_baseline
        self._emit_event("domain_set", domain, CompartmentID.THALAMUS)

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
        self.current_level = max(self.current_level, level)

    def fast_balance_loop(
        self,
        vestibular_input: np.ndarray,
        proprio_input: np.ndarray,
    ) -> Optional[float]:
        if not self.active_compartments.get(CompartmentID.CEREBELLAR, False):
            return None
        correction = float(
            np.clip(
                np.mean(vestibular_input) * 0.6 + np.mean(proprio_input) * 0.4,
                -0.1,
                0.1,
            )
        )
        self.balance_correction = correction
        self._emit_event("balance_correction", correction, CompartmentID.CEREBELLAR)
        return correction

    def tick(
        self,
        token_ids: Any,  # torch.Tensor when torch available, else np.ndarray
        token_confidence: float = 0.7,
        vestibular_input: Optional[np.ndarray] = None,
        proprio_input: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        One full 40 Hz inference cycle.

        Args:
            token_ids: Input tokens (torch.Tensor [1, T] or numpy [1, T]).
            token_confidence: Confidence from resolver (0..1).
            vestibular_input: Optional fast-loop vestibular signal.
            proprio_input: Optional fast-loop proprioceptive signal.

        Returns:
            Dict with state, signals, and metrics from this cycle.
        """
        self.step += 1
        has_torch = _TORCH and bool(self.compartments)

        # Coerce numpy inputs to torch if needed
        if has_torch and not isinstance(token_ids, torch.Tensor):
            token_ids = torch.tensor(token_ids, dtype=torch.long)

        # Fast balance loop
        if self.current_domain and self.domain_constants.get(
            self.current_domain, DomainConstants(GateGrade.GREEN, 0.5, 0.5, 0.5)
        ).balance_required:
            if vestibular_input is not None and proprio_input is not None:
                self.fast_balance_loop(vestibular_input, proprio_input)

        # STATE: PERCEIVE
        self.state = InferenceCycleState.PERCEIVE
        self._emit_event("state_enter", None, CompartmentID.THALAMUS)

        temperature = 0.7
        arousal = 0.5

        if has_torch:
            device = token_ids.device
            occ = self.compartments[CompartmentID.OCCIPITAL]
            x = occ(token_ids, self.state)
            brainstem = self.compartments[CompartmentID.BRAINSTEM]
            x, temperature, arousal = brainstem(x, self.state)
            thalamus = self.compartments[CompartmentID.THALAMUS]
            doubt_baseline = (
                self.domain_constants[self.current_domain].doubt_baseline
                if self.current_domain in self.domain_constants
                else 0.5
            )
            new_doubt = thalamus.compute_doubt(token_confidence, doubt_baseline)
        else:
            new_doubt = 0.7 * 0.5 + 0.3 * (1.0 - token_confidence)

        self.doubt = self._ema_update(self.doubt, new_doubt)
        self._emit_event("doubt", self.doubt, CompartmentID.THALAMUS)

        # Compartment processing (torch only)
        compartment_outputs: Dict[CompartmentID, Any] = {}
        mag_attn = None
        limbic_signals = {
            "valence": 0.0,
            "arousal": 0.0,
            "urgency": 0.0,
        }

        # Coerce limbic signals to tensors if torch is available
        if has_torch and isinstance(limbic_signals.get("urgency"), float):
            device = token_ids.device
            limbic_signals = {
                k: torch.tensor([v], device=device, dtype=torch.float)
                for k, v in limbic_signals.items()
            }

        if has_torch:
            if self.active_compartments[CompartmentID.PARIETAL]:
                p_out, mag_attn = self.compartments[CompartmentID.PARIETAL](x)
                compartment_outputs[CompartmentID.PARIETAL] = p_out
            if self.active_compartments[CompartmentID.TEMPORAL]:
                t_out, _ = self.compartments[CompartmentID.TEMPORAL](x)
                compartment_outputs[CompartmentID.TEMPORAL] = t_out
            if self.active_compartments[CompartmentID.FRONTAL]:
                frontal = self.compartments[CompartmentID.FRONTAL]
                f_out = frontal(compartment_outputs, CompartmentID.FRONTAL)
                compartment_outputs[CompartmentID.FRONTAL] = f_out
            if self.active_compartments[CompartmentID.LIMBIC]:
                limbic_signals = self.compartments[CompartmentID.LIMBIC](x)
                compartment_outputs[CompartmentID.LIMBIC] = x
            compartment_outputs[CompartmentID.BRAINSTEM] = x
            compartment_outputs[CompartmentID.OCCIPITAL] = x

            priorities = thalamus(compartment_outputs)
        else:
            priorities = np.ones(1)

        # STATE: QUERY
        self.state = InferenceCycleState.QUERY
        if self.doubt > 0.6 and self.active_compartments[CompartmentID.TEMPORAL]:
            self._emit_event("query_trigger", self.doubt, CompartmentID.TEMPORAL)

        # STATE: CANDIDATE_GEN
        self.state = InferenceCycleState.CANDIDATE_GEN

        # STATE: GATE
        self.state = InferenceCycleState.GATE
        if has_torch:
            self.salience = self._ema_update(
                self.salience, priorities.mean().item()
            )
            new_conflict = priorities.var().item()
        else:
            new_conflict = 0.0
        self.salience = self._ema_update(self.salience, 0.5)
        self.conflict = self._ema_update(self.conflict, new_conflict)
        self._emit_event("salience", self.salience, CompartmentID.THALAMUS)
        self._emit_event("conflict", self.conflict, CompartmentID.PARIETAL)

        # STATE: SETTLE
        self.state = InferenceCycleState.SETTLE
        settle_ticks = 0
        while self.conflict > 0.5 and settle_ticks < 5:
            self.conflict = self._ema_update(self.conflict, self.conflict * 0.9)
            settle_ticks += 1
            self._emit_event("settle_retry", settle_ticks, CompartmentID.THALAMUS)

        # STATE: EMIT
        self.state = InferenceCycleState.EMIT
        next_token_val = 0
        mode_val = 1  # probabilistic by default

        if has_torch:
            motor_bus = self.compartments[CompartmentID.MOTOR_BUS]
            motor_bus.balance_correction = self.balance_correction
            fused = motor_bus(compartment_outputs, priorities, limbic_signals)
            if self.active_compartments[CompartmentID.CEREBELLAR]:
                cerebellar = self.compartments[CompartmentID.CEREBELLAR]
                fused = cerebellar(fused.unsqueeze(1)).squeeze(1)
            logits, mode_probs = self.output_head(fused)
            next_token, mode = self.output_head.sample(
                fused, temperature=temperature
            )
            next_token_val = next_token.item()
            mode_val = mode.item()

        self._emit_event(
            "output_token", next_token_val, CompartmentID.MOTOR_BUS
        )

        # STATE: SELF_REFERENCE
        self.state = InferenceCycleState.SELF_REFERENCE
        if mag_attn is not None:
            self.mag_saturation = mag_attn.mean().item()
            if self.mag_saturation > 0.3 and self.current_level < 3:
                self.develop_to_level(self.current_level + 1)

        if (
            self.conflict < 0.3
            and self.current_domain
            and self.current_domain in self.domain_constants
        ):
            dc = self.domain_constants[self.current_domain]
            dc.doubt_baseline *= 0.99

        if self.conflict < 0.2 and self.active_compartments[CompartmentID.TEMPORAL] and has_torch:
            temporal = self.compartments[CompartmentID.TEMPORAL]
            if compartment_outputs.get(CompartmentID.OCCIPITAL) is not None:
                fused_state = compartment_outputs[CompartmentID.OCCIPITAL].mean(dim=1)
                temporal.store(fused_state.detach(), fused_state.detach())

        self.state = InferenceCycleState.IDLE

        return {
            "output_token": next_token_val,
            "mode": mode_val,
            "doubt": self.doubt,
            "salience": self.salience,
            "conflict": self.conflict,
            "temperature": temperature,
            "arousal": arousal,
            "mag_saturation": self.mag_saturation,
            "level": self.current_level,
            "state_sequence": [
                s.value
                for s in [
                    InferenceCycleState.PERCEIVE,
                    InferenceCycleState.QUERY,
                    InferenceCycleState.CANDIDATE_GEN,
                    InferenceCycleState.GATE,
                    InferenceCycleState.SETTLE,
                    InferenceCycleState.EMIT,
                    InferenceCycleState.SELF_REFERENCE,
                ]
            ],
            "step": self.step,
        }

    def get_event_snapshot(self) -> List[Dict[str, Any]]:
        return self.event_log.snapshot()

    def get_state(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "step": self.step,
            "doubt": self.doubt,
            "salience": self.salience,
            "conflict": self.conflict,
            "mag_saturation": self.mag_saturation,
            "level": self.current_level,
            "domain": self.current_domain,
            "active_compartments": {
                c.value: active for c, active in self.active_compartments.items()
            },
            "n_events": len(self.event_log.events),
            "n_gaps": len(self.ptsd_gaps),
        }
