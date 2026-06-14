"""
Brain-Compartment Mixture of Experts — 8 anatomical brain regions as nn.Module experts.

**Variant:** Full 8-compartment MoE with SC/FC connectome matrices, developmental
gestation, DPM-gated output, and G/Y/R coaching signals. Each compartment has a
distinct internal architecture — they are not interchangeable FFNs.

Architecture:
  1. OccipitalExpert  — Token → embedding  (WHAT → Q)
  2. BrainstemExpert  — Positional encoding, temperature, epoch, circadian phase
  3. ThalamicRelay    — Priority gating, homeostatic drives, doubt computation
  4. ParietalExpert   — Cross-attention to MAG taxonomy nodes (WHERE → K)
  5. TemporalExpert   — Pattern store/retrieve (WHEN → V)
  6. LimbicExpert     — Valence/Arousal/Urgency modulation (WHY)
  7. FrontalRouter    — Connectome-gated cross-compartment attention (HOW: plan)
  8. CerebellarExpert — Refinement/smoothing (HOW: refine)
  9. MotorSignalBus   — Fuse compartment outputs → final representation
  10. DPMGatedOutput  — D/P/M-gated sampling (Deterministic / Probabilistic / Morphological)

Lineage: legacy/src_000/magi/human_cognitive_template.py (2025-05)
Use case: Compartment ablation studies, connectome analysis, biological-fidelity experiments.
Parameters: ~25M (tiny: hidden_dim=256, n_heads=4, n_layers=4)
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH = True
except ImportError:
    _TORCH = False

# ── spaCy is optional (for coaching system only) ────────────────────────────
try:
    import spacy
    from spacy.matcher import Matcher

    _SPACY = True
except ImportError:
    _SPACY = False


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Enums
# ═══════════════════════════════════════════════════════════════════════════════


class CompartmentID(Enum):
    FRONTAL = "Frontal_Lobe"
    PARIETAL = "Parietal_Lobe"
    TEMPORAL = "Temporal_Lobe"
    OCCIPITAL = "Occipital_Lobe"
    CEREBELLUM = "Cerebellum"
    BRAINSTEM = "Brainstem"
    DIENCEPHALON = "Diencephalon"
    LIMBIC = "Limbic_System"
    MOTOR_BUS = "Motor_Bus"


class DPMMode(Enum):
    DETERMINISTIC = 0
    PROBABILISTIC = 1
    MORPHOLOGICAL = 2


class GYRGrade(Enum):
    G = "G"
    Y = "Y"
    R = "R"


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Configuration Dataclasses
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class MoEConfig:
    """Configuration for the brain-compartment MoE variant."""

    vocab_size: int = 50000
    embed_dim: int = 256
    hidden_dim: int = 256
    n_heads: int = 4
    max_seq_len: int = 512
    n_compartments: int = 9
    pattern_store_size: int = 5000
    mag_nodes: int = 387
    dpm_weights: Tuple[float, float, float] = (0.15, 0.85, 0.0)
    dropout: float = 0.1
    n_epochs: int = 13


@dataclass
class ConnectomeConfig:
    """Structural and functional connectivity between brain compartments."""

    compartment_ids: List[str] = field(default_factory=list)
    sc_matrix: Optional[torch.Tensor] = None  # [C, C]
    fc_matrix: Optional[torch.Tensor] = None  # [C, C]
    compartment_to_idx: Dict[str, int] = field(default_factory=dict)


@dataclass
class ComplexityLevel:
    """One level in the developmental gestation hierarchy."""

    level: int
    compartments_active: List[CompartmentID]
    connectome_edges_enabled: float
    mag_dependency_nodes: List[str]
    mag_saturation_threshold: float
    language_layers_active: List[str] = field(default_factory=list)


@dataclass
class CoachingSignal:
    """G/Y/R coaching feedback packet."""

    signal_id: str
    target_token_idx: int
    compartment: CompartmentID
    grade: GYRGrade
    attribution: Optional[str] = None
    exit_code: Optional[int] = None
    blame_propagation: List[Dict] = field(default_factory=list)
    ptsd_gap_id: Optional[str] = None
    timestamp: str = ""


@dataclass
class PTGap:
    """Unresolved PTSD gap for later replay/consolidation."""

    gap_id: str
    compartment: CompartmentID
    context_hidden: torch.Tensor
    context_tokens: List[int]
    created_ts: str
    resolved: bool = False
    fix_hidden: Optional[torch.Tensor] = None


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Brain Compartment Experts
# ═══════════════════════════════════════════════════════════════════════════════

if _TORCH:

    class BrainstemExpert(nn.Module):
        """Autonomic regulation: positional encoding, epoch embedding, temperature, dropout."""

        def __init__(self, hidden_dim: int, max_seq_len: int, n_epochs: int = 13):
            super().__init__()
            self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
            self.epoch_embedding = nn.Embedding(n_epochs, hidden_dim)
            self.base_temperature = nn.Parameter(torch.tensor(0.7))
            self.dropout_scheduler = nn.Parameter(torch.tensor(0.1))

        def forward(
            self, x: torch.Tensor, epoch_idx: int = 0
        ) -> Tuple[torch.Tensor, float, float]:
            B, T, H = x.shape
            device = x.device
            positions = torch.arange(T, device=device).unsqueeze(0)
            pos_emb = self.pos_embedding(positions)
            epoch_emb = self.epoch_embedding(
                torch.tensor([epoch_idx], device=device)
            ).unsqueeze(1)
            temp = torch.sigmoid(self.base_temperature) * 2.0
            drop = torch.sigmoid(self.dropout_scheduler) * 0.5
            return x + pos_emb + epoch_emb, temp.item(), drop.item()

    class OccipitalExpert(nn.Module):
        """Token embedding and input projection (WHAT/WHO → Q)."""

        def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int):
            super().__init__()
            self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.proj = (
                nn.Linear(embed_dim, hidden_dim)
                if embed_dim != hidden_dim
                else nn.Identity()
            )

        def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
            return self.proj(self.token_embedding(token_ids))

    class ThalamicRelay(nn.Module):
        """Diencephalon: sensory relay, priority gating, homeostatic drives, doubt."""

        def __init__(self, hidden_dim: int, n_compartments: int):
            super().__init__()
            self.priority_proj = nn.Linear(hidden_dim, n_compartments)
            self.homeostatic_drives = nn.Parameter(torch.ones(n_compartments) * 0.5)

        def forward(
            self, compartment_outputs: Dict[CompartmentID, torch.Tensor]
        ) -> torch.Tensor:
            keys = list(compartment_outputs.keys())
            tensors = torch.stack(
                [compartment_outputs[k].mean(dim=(1, 2)) for k in keys], dim=-1
            )
            priorities = torch.sigmoid(
                self.priority_proj(
                    compartment_outputs[list(keys)[0]]
                    .mean(dim=1)
                    .mean(dim=0)
                    .unsqueeze(0)
                )
                + self.homeostatic_drives[: len(keys)]
            )
            return priorities.squeeze(0)  # [n_active]

    class ParietalExpert(nn.Module):
        """Cross-attention to MAG taxonomy nodes with domain attribution masking (WHERE → K)."""

        def __init__(
            self,
            hidden_dim: int,
            n_heads: int,
            domain_mask: torch.Tensor,
            node_hvs: torch.Tensor,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.register_buffer("domain_mask", domain_mask)
            self.register_buffer("node_hvs", node_hvs)
            self.cross_attn = nn.MultiheadAttention(
                hidden_dim, n_heads, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(hidden_dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, H = x.shape
            N, D = self.node_hvs.shape
            node_hvs_expanded = self.node_hvs.unsqueeze(0).expand(B, -1, -1)
            key_padding_mask = ~self.domain_mask.unsqueeze(0).expand(B, -1)
            attn_out, _ = self.cross_attn(
                x, node_hvs_expanded, node_hvs_expanded,
                key_padding_mask=key_padding_mask,
            )
            return self.norm(x + self.dropout(attn_out))

    class TemporalExpert(nn.Module):
        """Pattern store and retrieval (WHEN → V, episodic index)."""

        def __init__(self, hidden_dim: int, pattern_store_size: int = 10000):
            super().__init__()
            self.register_buffer(
                "pattern_keys", torch.randn(pattern_store_size, hidden_dim) * 0.02
            )
            self.register_buffer(
                "pattern_values", torch.zeros(pattern_store_size, hidden_dim)
            )
            self.register_buffer(
                "pattern_logits", torch.zeros(pattern_store_size, 1)
            )
            self.pattern_usage = nn.Parameter(torch.zeros(pattern_store_size))
            self.query_proj = nn.Linear(hidden_dim, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

        def retrieve(
            self, query: torch.Tensor, top_k: int = 5
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            q = self.query_proj(query)
            scores = F.cosine_similarity(
                q.unsqueeze(1), self.pattern_keys.unsqueeze(0), dim=-1
            )
            topk_scores, topk_idx = torch.topk(scores, top_k, dim=-1)
            retrieved = self.pattern_values[topk_idx]
            return retrieved, topk_scores

        def update_pattern(self, key: torch.Tensor, value: torch.Tensor, idx: int):
            with torch.no_grad():
                self.pattern_keys[idx] = key.detach()
                self.pattern_values[idx] = value.detach()
                self.pattern_usage[idx] += 1

        def forward(
            self, x: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            B, T, H = x.shape
            query = x[:, -1, :]
            retrieved, scores = self.retrieve(query, top_k=5)
            memory_context = (
                retrieved.mean(dim=1).unsqueeze(1).expand(-1, T, -1)
            )
            return self.norm(x + memory_context), scores

    class LimbicExpert(nn.Module):
        """Emotional modulation: valence, arousal, urgency (WHY)."""

        def __init__(self, hidden_dim: int):
            super().__init__()
            self.value_proj = nn.Linear(hidden_dim, 3)

        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            B = x.shape[0]
            rep = x[:, -1, :] if x.dim() == 3 else x
            vau = torch.sigmoid(self.value_proj(rep))
            return {
                "valence": vau[:, 0],
                "arousal": vau[:, 1],
                "urgency": vau[:, 2],
            }

    class FrontalRouter(nn.Module):
        """Executive function: connectome-gated cross-compartment attention (HOW: plan)."""

        def __init__(
            self,
            hidden_dim: int,
            n_heads: int,
            connectome: ConnectomeConfig,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.connectome = connectome
            self.n_compartments = len(connectome.compartment_ids)
            self.gate_proj = nn.Linear(hidden_dim, self.n_compartments)
            self.sc_bias = nn.Parameter(
                torch.zeros(self.n_compartments, self.n_compartments)
            )
            self.fc_bias = nn.Parameter(
                torch.zeros(self.n_compartments, self.n_compartments)
            )
            self.cross_attn = nn.MultiheadAttention(
                hidden_dim, n_heads, dropout=dropout, batch_first=True
            )
            self.dropout = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(hidden_dim)

        def get_effective_connectivity(self) -> torch.Tensor:
            sc = (
                self.connectome.sc_matrix[: self.n_compartments, : self.n_compartments]
                + self.sc_bias
            )
            fc = (
                self.connectome.fc_matrix[: self.n_compartments, : self.n_compartments]
                + self.fc_bias
            )
            effective = (sc + fc) / 2.0
            return torch.sigmoid(effective)

        def forward(
            self,
            compartment_states: Dict[CompartmentID, torch.Tensor],
            query_compartment: CompartmentID,
        ) -> torch.Tensor:
            effective_conn = self.get_effective_connectivity()
            q_idx = self.connectome.compartment_to_idx.get(
                query_compartment.value, 0
            )
            keys = list(compartment_states.keys())
            kv_tensor = torch.stack(
                [compartment_states[k] for k in keys], dim=1
            )  # [B, C, H]
            q_tensor = compartment_states[query_compartment].unsqueeze(
                1
            )  # [B, 1, H]
            conn_mask = effective_conn[q_idx]
            key_padding_mask = (conn_mask < 0.2).unsqueeze(0)
            attn_out, _ = self.cross_attn(
                q_tensor, kv_tensor, kv_tensor, key_padding_mask=key_padding_mask
            )
            return self.norm(
                q_tensor + self.dropout(attn_out)
            ).squeeze(1)

    class CerebellarExpert(nn.Module):
        """Refinement and smoothing (HOW: refine, fast balance loop)."""

        def __init__(self, hidden_dim: int):
            super().__init__()
            self.smoother = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 2:
                x = x.unsqueeze(1)
            return self.norm(x + self.smoother(x))

    class MotorSignalBus(nn.Module):
        """Fuse compartment outputs into final representation."""

        def __init__(self, hidden_dim: int, n_compartments: int):
            super().__init__()
            self.fusion_proj = nn.Linear(
                hidden_dim * n_compartments, hidden_dim
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(
            self,
            compartment_outputs: Dict[CompartmentID, torch.Tensor],
            priorities: torch.Tensor,
            limbic_signals: Dict[str, torch.Tensor],
        ) -> torch.Tensor:
            canonical_order = [
                CompartmentID.FRONTAL,
                CompartmentID.PARIETAL,
                CompartmentID.TEMPORAL,
                CompartmentID.OCCIPITAL,
                CompartmentID.CEREBELLUM,
                CompartmentID.DIENCEPHALON,
                CompartmentID.LIMBIC,
                CompartmentID.BRAINSTEM,
            ]
            tensors = []
            for comp in canonical_order:
                if comp in compartment_outputs:
                    rep = compartment_outputs[comp].mean(dim=1)
                    tensors.append(rep)
            if not tensors:
                raise ValueError("No compartment outputs available")
            stacked = torch.cat(tensors, dim=-1)
            fused = self.fusion_proj(stacked)
            if "urgency" in limbic_signals:
                urgency = limbic_signals["urgency"].unsqueeze(-1)
                fused = fused * (1.0 + urgency * 0.1)
            return self.norm(fused)

    class DPMGatedOutput(nn.Module):
        """D/P/M-gated output with coaching self-assessment."""

        def __init__(
            self,
            hidden_dim: int,
            vocab_size: int,
            dpm_weights: Tuple[float, float, float],
        ):
            super().__init__()
            self.output_proj = nn.Linear(hidden_dim, vocab_size, bias=False)
            self.mode_classifier = nn.Linear(hidden_dim, 3)
            self.register_buffer(
                "dpm_weights", torch.tensor(dpm_weights, dtype=torch.float)
            )
            self.coaching_proj = nn.Linear(hidden_dim, 3)

        def forward(
            self, hidden_states: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if hidden_states.dim() == 3:
                hidden_states = hidden_states[:, -1, :]
            logits = self.output_proj(hidden_states)
            mode_logits = self.mode_classifier(hidden_states) + torch.log(
                self.dpm_weights.unsqueeze(0) + 1e-8
            )
            mode_probs = F.softmax(mode_logits, dim=-1)
            coach_logits = self.coaching_proj(hidden_states)
            return logits, mode_probs, coach_logits

        def sample(
            self,
            hidden_states: torch.Tensor,
            temperature: float = 1.0,
            top_k: Optional[int] = 50,
            top_p: Optional[float] = 0.9,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            logits, mode_probs, _ = self.forward(hidden_states)
            B = logits.shape[0]
            det_mask = mode_probs[:, 0] > 0.8
            prob_mask = ~det_mask

            tokens = torch.zeros(
                B, 1, dtype=torch.long, device=hidden_states.device
            )
            modes = torch.zeros(B, dtype=torch.long, device=hidden_states.device)

            if det_mask.any():
                tokens[det_mask] = logits[det_mask].argmax(dim=-1, keepdim=True)
                modes[det_mask] = 0

            if prob_mask.any():
                p_logits = logits[prob_mask] / temperature
                if top_k is not None:
                    topk_vals, _ = torch.topk(p_logits, top_k, dim=-1)
                    p_logits[p_logits < topk_vals[:, -1:]] = -float("inf")
                if top_p is not None:
                    sorted_l, sorted_i = torch.sort(p_logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    remove = cum > top_p
                    remove[:, 0] = False
                    indices_to_remove = remove.scatter(1, sorted_i, remove)
                    p_logits[indices_to_remove] = -float("inf")
                probs = F.softmax(p_logits, dim=-1)
                tokens[prob_mask] = torch.multinomial(probs, num_samples=1)
                modes[prob_mask] = 1

            return tokens, modes


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Coaching System (spaCy-based, optional)
# ═══════════════════════════════════════════════════════════════════════════════

if _SPACY:

    class CoachingSystem:
        """External coaching using spaCy for linguistic grading."""

        def __init__(self, model_name: str = "en_core_web_sm"):
            self.nlp = spacy.load(model_name)
            self.matcher = Matcher(self.nlp.vocab)

        def grade_output(
            self,
            generated_text: str,
            compartment: CompartmentID = CompartmentID.MOTOR_BUS,
        ) -> List[CoachingSignal]:
            signals = []
            doc = self.nlp(generated_text)
            timestamp = str(int(time.time()))

            for sent in doc.sents:
                for token in sent:
                    if token.dep_ == "nsubj" and token.head.pos_ == "VERB":
                        subj_num = "S" if token.tag_ in ["NN", "NNP", "PRP"] else "P"
                        verb_num = "S" if token.head.tag_ in ["VBZ"] else "P"
                        if subj_num != verb_num:
                            signals.append(
                                CoachingSignal(
                                    signal_id=str(uuid.uuid4())[:8],
                                    target_token_idx=token.i,
                                    compartment=compartment,
                                    grade=GYRGrade.Y,
                                    attribution="DEP:subject_verb_agreement",
                                    timestamp=timestamp,
                                )
                            )

            if not signals:
                signals.append(
                    CoachingSignal(
                        signal_id=str(uuid.uuid4())[:8],
                        target_token_idx=0,
                        compartment=compartment,
                        grade=GYRGrade.G,
                        timestamp=timestamp,
                    )
                )
            return signals

else:
    CoachingSystem = None  # type: ignore


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Full Human Cognitive Model
# ═══════════════════════════════════════════════════════════════════════════════

if _TORCH:

    class HumanCognitiveModel(nn.Module):
        """Complete brain-compartment MoE model with developmental gestation."""

        Config = MoEConfig  # accessible as HumanCognitiveModel.Config

        def __init__(
            self,
            vocab_size: int,
            embed_dim: int,
            hidden_dim: int,
            n_heads: int,
            max_seq_len: int,
            connectome_cfg: ConnectomeConfig,
            complexity_levels: List[ComplexityLevel],
            dpm_weights: Tuple[float, float, float],
            node_hvs: torch.Tensor,
            domain_mask: torch.Tensor,
            mag_embedding: Optional[torch.Tensor] = None,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.vocab_size = vocab_size
            self.hidden_dim = hidden_dim
            self.connectome_cfg = connectome_cfg
            self.complexity_levels = complexity_levels
            self.current_level = 0

            self.brainstem = BrainstemExpert(hidden_dim, max_seq_len)
            self.occipital = OccipitalExpert(vocab_size, embed_dim, hidden_dim)
            self.thalamus = ThalamicRelay(
                hidden_dim, len(connectome_cfg.compartment_ids)
            )
            self.frontal = FrontalRouter(
                hidden_dim, n_heads, connectome_cfg, dropout
            )
            self.parietal = ParietalExpert(
                hidden_dim, n_heads, domain_mask, node_hvs, dropout
            )
            self.temporal = TemporalExpert(hidden_dim, pattern_store_size=5000)
            self.limbic = LimbicExpert(hidden_dim)
            self.cerebellum = CerebellarExpert(hidden_dim)
            self.motor_bus = MotorSignalBus(
                hidden_dim, len(connectome_cfg.compartment_ids)
            )
            self.output_head = DPMGatedOutput(hidden_dim, vocab_size, dpm_weights)

            if mag_embedding is not None:
                self.register_buffer("mag_embedding", mag_embedding)
            else:
                self.register_buffer(
                    "mag_embedding", torch.randn(hidden_dim) * 0.02
                )

            self.active_compartments: Dict[CompartmentID, bool] = {
                c: False for c in CompartmentID
            }
            self.active_compartments[CompartmentID.BRAINSTEM] = True
            self.active_compartments[CompartmentID.OCCIPITAL] = True
            self.active_compartments[CompartmentID.DIENCEPHALON] = True
            self.active_compartments[CompartmentID.MOTOR_BUS] = True

            self.ptsd_gaps: List[PTGap] = []

        def is_compartment_active(self, comp: CompartmentID) -> bool:
            return self.active_compartments.get(comp, False)

        def develop_to_level(self, target_level: int):
            if 0 <= target_level < len(self.complexity_levels):
                for comp in self.complexity_levels[target_level].compartments_active:
                    self.active_compartments[comp] = True
                self.current_level = target_level

        def forward(
            self,
            token_ids: torch.Tensor,
            epoch_idx: int = 0,
            return_all: bool = False,
        ) -> Union[torch.Tensor, Dict]:
            B, T = token_ids.shape
            device = token_ids.device

            token_emb = self.occipital(token_ids)
            x, temperature, drop = self.brainstem(token_emb, epoch_idx)
            x[:, 0, :] = x[:, 0, :] + self.mag_embedding[: x.size(2)]

            compartment_outputs: Dict[CompartmentID, torch.Tensor] = {}

            if self.is_compartment_active(CompartmentID.PARIETAL):
                compartment_outputs[CompartmentID.PARIETAL] = self.parietal(x)
            if self.is_compartment_active(CompartmentID.TEMPORAL):
                temp_out, _ = self.temporal(x)
                compartment_outputs[CompartmentID.TEMPORAL] = temp_out
            if self.is_compartment_active(CompartmentID.FRONTAL):
                compartment_outputs[CompartmentID.FRONTAL] = x
            if self.is_compartment_active(CompartmentID.LIMBIC):
                compartment_outputs[CompartmentID.LIMBIC] = x
            if self.is_compartment_active(CompartmentID.CEREBELLUM):
                compartment_outputs[CompartmentID.CEREBELLUM] = x
            if self.is_compartment_active(CompartmentID.DIENCEPHALON):
                compartment_outputs[CompartmentID.DIENCEPHALON] = x

            compartment_outputs[CompartmentID.BRAINSTEM] = x
            compartment_outputs[CompartmentID.OCCIPITAL] = x

            priorities = (
                self.thalamus(compartment_outputs)
                if compartment_outputs
                else torch.ones(1, device=device)
            )

            limbic_signals: Dict[str, torch.Tensor] = {}
            if self.is_compartment_active(CompartmentID.LIMBIC):
                limbic_signals = self.limbic(x)

            fused = self.motor_bus(compartment_outputs, priorities, limbic_signals)

            if self.is_compartment_active(CompartmentID.CEREBELLUM):
                fused = self.cerebellum(fused.unsqueeze(1)).squeeze(1)

            logits, mode_probs, coach_logits = self.output_head(fused)

            if return_all:
                return {
                    "logits": logits,
                    "mode_probs": mode_probs,
                    "coach_logits": coach_logits,
                    "temperature": temperature,
                    "dropout": drop,
                    "priorities": priorities,
                    "limbic_signals": limbic_signals,
                    "compartment_outputs": compartment_outputs,
                }
            return logits

        @torch.no_grad()
        def generate(
            self,
            prompt_ids: torch.Tensor,
            max_new_tokens: int = 50,
            epoch_idx: int = 0,
            eos_token_id: Optional[int] = None,
        ) -> Tuple[torch.Tensor, List[CoachingSignal], List[int]]:
            self.eval()
            generated = prompt_ids.clone()
            mode_sequence = []
            coaching_signals = []

            for step in range(max_new_tokens):
                T_cur = generated.shape[1]
                if T_cur > 512:
                    generated = generated[:, -512:]

                output = self.forward(
                    generated, epoch_idx=epoch_idx, return_all=True
                )
                logits = output["logits"]
                temperature = output["temperature"]

                next_token, mode = self.output_head.sample(
                    logits, temperature=temperature, top_k=50, top_p=0.9
                )
                mode_sequence.append(mode.item())

                coach_grade = output["coach_logits"].argmax(dim=-1).item()
                if coach_grade > 0:
                    signal = CoachingSignal(
                        signal_id=str(uuid.uuid4())[:8],
                        target_token_idx=step,
                        compartment=CompartmentID.MOTOR_BUS,
                        grade=GYRGrade.Y if coach_grade == 1 else GYRGrade.R,
                        attribution=f"SELF:coach_logit_{coach_grade}",
                        timestamp=str(int(time.time())),
                    )
                    coaching_signals.append(signal)

                generated = torch.cat([generated, next_token], dim=1)

                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break

            return generated, coaching_signals, mode_sequence

        def apply_coaching(
            self,
            signals: List[CoachingSignal],
            hidden_states: Optional[torch.Tensor] = None,
        ):
            for signal in signals:
                if signal.grade == GYRGrade.G:
                    if (
                        signal.compartment == CompartmentID.TEMPORAL
                        and hidden_states is not None
                    ):
                        q = self.temporal.query_proj(hidden_states)
                        _, topk_idx = torch.topk(
                            F.cosine_similarity(
                                q.unsqueeze(1),
                                self.temporal.pattern_keys.unsqueeze(0),
                                dim=-1,
                            ),
                            k=1,
                        )
                        with torch.no_grad():
                            self.temporal.pattern_usage[topk_idx] += 1
                elif signal.grade == GYRGrade.Y:
                    if signal.attribution and hidden_states is not None:
                        idx = torch.randint(
                            0,
                            self.temporal.pattern_keys.shape[0],
                            (1,),
                        ).item()
                        self.temporal.update_pattern(
                            hidden_states.detach(), hidden_states.detach(), idx
                        )
                elif signal.grade == GYRGrade.R:
                    gap = PTGap(
                        gap_id=signal.ptsd_gap_id or str(uuid.uuid4())[:8],
                        compartment=signal.compartment,
                        context_hidden=hidden_states.detach()
                        if hidden_states is not None
                        else torch.zeros(self.hidden_dim),
                        context_tokens=[],
                        created_ts=signal.timestamp,
                    )
                    self.ptsd_gaps.append(gap)

        def num_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())


# ── Factory function ────────────────────────────────────────────────────────


def make_default_model(config: Optional[MoEConfig] = None) -> "HumanCognitiveModel":
    """Build a HumanCognitiveModel with sensible defaults for quick testing."""
    cfg = config or MoEConfig()

    compartment_list = [
        CompartmentID.BRAINSTEM,
        CompartmentID.OCCIPITAL,
        CompartmentID.DIENCEPHALON,
        CompartmentID.PARIETAL,
        CompartmentID.TEMPORAL,
        CompartmentID.LIMBIC,
        CompartmentID.FRONTAL,
        CompartmentID.CEREBELLUM,
        CompartmentID.MOTOR_BUS,
    ]

    # Mock connectome (random initialization when no real data)
    sc = torch.randn(len(compartment_list), len(compartment_list)) * 0.1
    fc = torch.randn(len(compartment_list), len(compartment_list)) * 0.1
    connectome = ConnectomeConfig(
        compartment_ids=[c.value for c in compartment_list],
        sc_matrix=sc,
        fc_matrix=fc,
        compartment_to_idx={c.value: i for i, c in enumerate(compartment_list)},
    )

    complexity_levels = [
        ComplexityLevel(
            level=0,
            compartments_active=[
                CompartmentID.BRAINSTEM,
                CompartmentID.OCCIPITAL,
                CompartmentID.DIENCEPHALON,
            ],
            connectome_edges_enabled=0.1,
            mag_dependency_nodes=["MAG.000"],
            mag_saturation_threshold=0.3,
        ),
        ComplexityLevel(
            level=1,
            compartments_active=[CompartmentID.FRONTAL, CompartmentID.PARIETAL],
            connectome_edges_enabled=0.3,
            mag_dependency_nodes=["MAG.060"],
            mag_saturation_threshold=0.3,
        ),
        ComplexityLevel(
            level=2,
            compartments_active=[CompartmentID.TEMPORAL, CompartmentID.LIMBIC],
            connectome_edges_enabled=0.5,
            mag_dependency_nodes=["MAG.100"],
            mag_saturation_threshold=0.3,
        ),
        ComplexityLevel(
            level=3,
            compartments_active=[CompartmentID.CEREBELLUM],
            connectome_edges_enabled=0.8,
            mag_dependency_nodes=["MAG.110"],
            mag_saturation_threshold=0.3,
            language_layers_active=["lexical", "syntax", "semantics"],
        ),
    ]

    domain_mask = torch.ones(cfg.mag_nodes, dtype=torch.bool)
    node_hvs = torch.randn(cfg.mag_nodes, cfg.hidden_dim) * 0.02
    mag_embedding = torch.randn(cfg.hidden_dim) * 0.02

    model = HumanCognitiveModel(
        vocab_size=cfg.vocab_size,
        embed_dim=cfg.embed_dim,
        hidden_dim=cfg.hidden_dim,
        n_heads=cfg.n_heads,
        max_seq_len=cfg.max_seq_len,
        connectome_cfg=connectome,
        complexity_levels=complexity_levels,
        dpm_weights=cfg.dpm_weights,
        node_hvs=node_hvs,
        domain_mask=domain_mask,
        mag_embedding=mag_embedding,
        dropout=cfg.dropout,
    )

    return model
