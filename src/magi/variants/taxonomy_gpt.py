"""
Taxonomy-Grounded GPT — dense decoder-only generative language model.

**Variant:** Dense single-transformer with frozen taxonomy cross-attention.
No compartment MoE splitting. Uses the uni_router_taxonomy for hard constraints
injected as attention bias (not learned).

Architecture (per layer):
  1. CausalSelfAttention      — standard masked multi-head self-attention
  2. AttributeGatedCrossAttn  — cross-attention to taxonomy nodes with:
       - axis_bias   [B,T,N]: per-token taxonomy prior (from SixW1HRouter)
       - gate_mask   [N]:     R/Y/G hard block
       - contrib_bias [N]:    contributes_to G-lock bonus
  3. Feed-forward network

6W1H operates at the candidate selection level (SixW1HRouter), not as attention heads.
L2 nodes are excluded from candidates if their L1 prerequisites are not grounded.

All taxonomy constraints are injected from build artifacts and are **frozen** (not trained):
  node_hvs [N, 10000], attn_tensors [N, 7], gate_index, relation_graph, slot_definitions

Lineage: experiments/v003/src/core/taxonomy_gpt.py (2025-05)
Use case: Domain-constrained QA, hard taxonomy constraints, ablation baseline vs MoE.
Parameters: ~18M (tiny: d_model=256, n_layers=4, n_heads=8)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH = True
except ImportError:
    _TORCH = False

# ── Canonical paths (from magi package) ──────────────────────────────────────
from magi.config import BUILD_DIR as _DEFAULT_BUILD_DIR


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Configuration
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class TaxonomyGPTConfig:
    """Configuration for the dense taxonomy-gated variant."""

    vocab_size: int = 2048
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    max_seq_len: int = 512
    dropout: float = 0.1
    d_node: int = 10_000
    top_k_nodes: int = 32
    attr_sim_thresh: float = 0.2
    build_dir: str = str(_DEFAULT_BUILD_DIR)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Inlined Dependencies (self-contained, adapted from v003)
# ═══════════════════════════════════════════════════════════════════════════════

# ── 2a. GateColor, NodeGateState, GateState, RYGGate ─────────────────────────


class GateColor(Enum):
    GREEN = "G"
    YELLOW = "Y"
    RED = "R"


@dataclass
class NodeGateState:
    node_id: str
    color: GateColor
    confidence: float = 0.0
    gap_threshold: float = 0.5
    ptsd_weight: float = 0.0
    brain_compartment: str = ""
    lock: bool = False


@dataclass
class GateState:
    """Manages R/Y/G state for all taxonomy nodes in a session."""

    nodes: Dict[str, NodeGateState] = field(default_factory=dict)

    def load_gate_index(self, gate_index: dict) -> None:
        for node_id, info in gate_index.items():
            default_color = GateColor(info.get("gate_default", "Y"))
            self.nodes[node_id] = NodeGateState(
                node_id=node_id,
                color=default_color,
                gap_threshold=float(info.get("gap_threshold", 0.5)),
                brain_compartment=info.get("brain_compartment", ""),
            )

    def gate(self, node_id: str) -> GateColor:
        n = self.nodes.get(node_id)
        return n.color if n else GateColor.YELLOW

    def is_open(self, node_id: str) -> bool:
        return self.gate(node_id) in (GateColor.GREEN, GateColor.YELLOW)

    def update_confidence(self, node_id: str, confidence: float) -> GateColor:
        n = self.nodes.get(node_id)
        if n is None:
            return GateColor.YELLOW
        n.confidence = confidence
        effective = confidence * (1.0 - n.ptsd_weight)
        if effective >= n.gap_threshold:
            if n.color != GateColor.RED:
                n.color = GateColor.GREEN
                n.lock = True
        elif effective >= n.gap_threshold * 0.5:
            if n.color != GateColor.RED:
                n.color = GateColor.YELLOW
                n.lock = False
        else:
            if n.color == GateColor.GREEN:
                n.color = GateColor.YELLOW
                n.lock = False
        return n.color

    def block(self, node_id: str) -> None:
        n = self.nodes.get(node_id)
        if n:
            n.color = GateColor.RED
            n.lock = False

    def unblock(self, node_id: str) -> None:
        n = self.nodes.get(node_id)
        if n:
            n.color = GateColor.YELLOW

    def update_ptsd(self, node_id: str, ptsd_weight: float) -> None:
        n = self.nodes.get(node_id)
        if n:
            n.ptsd_weight = max(0.0, min(1.0, ptsd_weight))

    def propagate_g_lock(self, node_id: str, relation_graph: dict) -> List[str]:
        n = self.nodes.get(node_id)
        if not n or not n.lock:
            return []
        propagated = []
        for target_id in relation_graph.get(node_id, {}).get("contributes_to", []):
            t = self.nodes.get(target_id)
            if t and t.color == GateColor.RED:
                pass
            elif t and t.color == GateColor.YELLOW:
                t.confidence = max(t.confidence, n.confidence * 0.6)
                propagated.append(target_id)
        return propagated

    def gate_mask(self, node_ids: List[str]) -> List[bool]:
        return [self.is_open(nid) for nid in node_ids]

    def snapshot(self) -> dict:
        return {
            nid: {"color": n.color.value, "confidence": n.confidence, "lock": n.lock}
            for nid, n in self.nodes.items()
            if n.color != GateColor.YELLOW
        }


@dataclass
class RYGGate:
    """Session-level R/Y/G gate controller. Wraps GateState."""

    state: GateState = field(default_factory=GateState)

    def __post_init__(self):
        # Allow init from a gate_index dict
        pass

    @classmethod
    def from_gate_index(cls, gate_index: dict) -> "RYGGate":
        gate = cls()
        gate.state.load_gate_index(gate_index)
        return gate

    def process_hop(
        self,
        node_id: str,
        confidence: float,
        ptsd_weight: float = 0.0,
        relation_graph: dict | None = None,
    ) -> GateColor:
        self.state.update_ptsd(node_id, ptsd_weight)
        color = self.state.update_confidence(node_id, confidence)
        if color == GateColor.GREEN and relation_graph:
            self.state.propagate_g_lock(node_id, relation_graph)
        return color

    def open_mask(self, node_ids: List[str]) -> List[bool]:
        return self.state.gate_mask(node_ids)


# ── 2b. SixW1HRouter ─────────────────────────────────────────────────────────

_6W1H_AXES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]
AXIS_TO_IDX = {ax: i for i, ax in enumerate(_6W1H_AXES)}
IDX_TO_AXIS = {i: ax for i, ax in enumerate(_6W1H_AXES)}

_L1_INDICES = {0, 1, 2}  # WHAT, WHERE, WHEN

_L2_NODE_DEPS: Dict[int, Tuple[int, ...]] = {
    3: (0, 1),  # WHY   ← WHAT + WHERE
    4: (1,),  # WHO   ← WHERE
    5: (0, 2),  # HOW   ← WHAT + WHEN
    6: (0, 1),  # WHICH ← WHAT + WHERE
}


@dataclass
class SixW1HRouter:
    """Stateless 6W1H router. Operates on numpy arrays (pre-attention)."""

    def route(
        self,
        axis_ids: np.ndarray,  # [B, T] int64
        node_attn_w: np.ndarray,  # [N, 7] float
        gate_mask: np.ndarray,  # [N] bool
        l1_grounded: Set[int],
        doubt: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        N = node_attn_w.shape[0]
        cand_mask = gate_mask.copy()
        dominant_axes = np.argmax(node_attn_w, axis=1)

        for l2_idx, deps in _L2_NODE_DEPS.items():
            is_l2_node = dominant_axes == l2_idx
            deps_met = all(d in l1_grounded for d in deps)
            if deps_met and doubt > 0.8:
                deps_met = False
            elif deps_met and doubt > 0.5:
                deps_met = len(l1_grounded) >= 2
            if not deps_met:
                cand_mask = cand_mask & ~is_l2_node

        B, T = axis_ids.shape
        safe_ids = np.clip(axis_ids, 0, 6)
        axis_bias = node_attn_w.T[safe_ids]  # [B, T, N]

        return cand_mask, axis_bias  # type: ignore[return-value]

    @staticmethod
    def default_axis_ids(B: int, T: int) -> np.ndarray:
        return np.zeros((B, T), dtype=np.int64)

    @staticmethod
    def all_l1_grounded() -> Set[int]:
        return {0, 1, 2}


# ── 2c. AttributeGatedCrossAttention ─────────────────────────────────────────

if _TORCH:

    class AttributeGatedCrossAttention(nn.Module):
        """Multi-head cross-attention from sequence tokens to taxonomy node HVs."""

        def __init__(
            self,
            d_model: int,
            n_heads: int,
            d_node: int = 10_000,
            dropout: float = 0.1,
        ):
            super().__init__()
            assert d_model % n_heads == 0
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_head = d_model // n_heads

            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_node, d_model, bias=False)
            self.v_proj = nn.Linear(d_node, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
            self.dropout = nn.Dropout(dropout)

        def forward(
            self,
            x: torch.Tensor,  # [B, T, d_model]
            node_hvs: torch.Tensor,  # [N_cand, d_node]
            axis_bias: torch.Tensor,  # [B, T, N_cand]
            gate_mask: torch.Tensor | None = None,  # [N_cand] bool
            contrib_bias: torch.Tensor | None = None,  # [N_cand] float
        ) -> torch.Tensor:
            B, T, _ = x.shape
            N = node_hvs.size(0)

            Q = self.q_proj(x)
            K = self.k_proj(node_hvs)
            V = self.v_proj(node_hvs)

            Q = Q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # [B,H,T,dh]
            K = K.view(N, self.n_heads, self.d_head).permute(1, 0, 2)  # [H,N,dh]
            V = V.view(N, self.n_heads, self.d_head).permute(1, 0, 2)  # [H,N,dh]

            scale = math.sqrt(self.d_head)
            scores = torch.einsum("bhtd,hnd->bhtn", Q, K) / scale

            # Taxonomy prior bias
            scores = scores + axis_bias.unsqueeze(1)

            # contributes_to G-lock bonus
            if contrib_bias is not None:
                scores = scores + contrib_bias.view(1, 1, 1, N)

            # R/Y/G hard block
            if gate_mask is not None:
                inf_mask = torch.zeros(N, device=x.device)
                inf_mask[~gate_mask] = float("-inf")
                scores = scores + inf_mask.view(1, 1, 1, N)

            attn = self.dropout(F.softmax(scores, dim=-1))
            out = torch.einsum("bhtn,hnd->bhtd", attn, V)
            out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
            return self.out_proj(out)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TaxonomyGPT Model
# ═══════════════════════════════════════════════════════════════════════════════

if _TORCH:

    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float):
            super().__init__()
            assert d_model % n_heads == 0
            self.n_heads = n_heads
            self.d_head = d_model // n_heads
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.out = nn.Linear(d_model, d_model, bias=False)
            self.drop = nn.Dropout(dropout)
            mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
            self.register_buffer("mask", mask.unsqueeze(0).unsqueeze(0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, C = x.shape
            qkv = self.qkv(x).split(C, dim=2)
            Q, K, V = (
                t.view(B, T, self.n_heads, self.d_head).transpose(1, 2) for t in qkv
            )
            scale = math.sqrt(self.d_head)
            scores = (Q @ K.transpose(-2, -1)) / scale
            scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            attn = self.drop(F.softmax(scores, dim=-1))
            out = (attn @ V).transpose(1, 2).contiguous().view(B, T, C)
            return self.out(out)

    class TaxonomyGPTLayer(nn.Module):
        def __init__(self, cfg: TaxonomyGPTConfig):
            super().__init__()
            self.norm1 = nn.LayerNorm(cfg.d_model)
            self.self_attn = CausalSelfAttention(
                cfg.d_model, cfg.n_heads, cfg.max_seq_len, cfg.dropout
            )
            self.norm2 = nn.LayerNorm(cfg.d_model)
            self.cross_attn = AttributeGatedCrossAttention(
                cfg.d_model, cfg.n_heads, cfg.d_node, cfg.dropout
            )
            self.norm3 = nn.LayerNorm(cfg.d_model)
            self.ffn = nn.Sequential(
                nn.Linear(cfg.d_model, 4 * cfg.d_model),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(4 * cfg.d_model, cfg.d_model),
            )

        def forward(
            self,
            x: torch.Tensor,  # [B, T, d_model]
            node_hvs: torch.Tensor,  # [N_cand, d_node]
            axis_bias: torch.Tensor,  # [B, T, N_cand]
            gate_mask: torch.Tensor,  # [N_cand] bool
            contrib_bias: torch.Tensor,  # [N_cand] float
        ) -> torch.Tensor:
            x = x + self.self_attn(self.norm1(x))
            x = x + self.cross_attn(self.norm2(x), node_hvs, axis_bias, gate_mask, contrib_bias)
            x = x + self.ffn(self.norm3(x))
            return x

    class TaxonomyGPT(nn.Module):
        """
        Taxonomy-grounded decoder-only language model.

        Forward accepts axis_ids [B, T] from the pipeline. If not provided,
        defaults to all-WHAT with all L1 grounded.
        """

        Config = TaxonomyGPTConfig  # accessible as TaxonomyGPT.Config

        def __init__(self, cfg: TaxonomyGPTConfig):
            super().__init__()
            self.cfg = cfg
            self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.drop = nn.Dropout(cfg.dropout)
            self.layers = nn.ModuleList(
                [TaxonomyGPTLayer(cfg) for _ in range(cfg.n_layers)]
            )
            self.norm_out = nn.LayerNorm(cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            self._router = SixW1HRouter()
            self._load_taxonomy_artifacts(cfg)
            self._gate = RYGGate.from_gate_index(self._gate_index)

        def _load_taxonomy_artifacts(self, cfg: TaxonomyGPTConfig) -> None:
            build = Path(cfg.build_dir)

            hvs_path = build / "node_hvs.pt"
            if hvs_path.exists():
                data = torch.load(hvs_path, map_location="cpu")
                self.node_ids: List[str] = data["node_ids"]
                hvs = data["node_hvs"].float()
            else:
                N = 435
                hvs = torch.randn(N, cfg.d_node)
                self.node_ids = [f"node_{i}" for i in range(N)]
            self.register_buffer("node_hvs", hvs)

            attn_path = build / "attn_tensors.json"
            if attn_path.exists():
                with open(attn_path) as f:
                    raw = json.load(f)
                attn_list = [raw.get(nid, [1 / 7] * 7) for nid in self.node_ids]
            else:
                attn_list = [[1 / 7] * 7] * len(self.node_ids)
            self.register_buffer(
                "attn_tensors", torch.tensor(attn_list, dtype=torch.float)
            )

            gate_path = build / "gate_index.json"
            self._gate_index: dict = {}
            if gate_path.exists():
                with open(gate_path) as f:
                    self._gate_index = json.load(f)

            rel_path = build / "relation_graph.json"
            self._relation_graph: dict = {}
            if rel_path.exists():
                with open(rel_path) as f:
                    self._relation_graph = json.load(f)

            slot_path = build / "slot_definitions.json"
            self._slot_defs: dict = {}
            if slot_path.exists():
                with open(slot_path) as f:
                    self._slot_defs = json.load(f)

        def _attribute_mask(self, query_attr_keys: Set[str]) -> torch.Tensor:
            if not query_attr_keys:
                return torch.ones(len(self.node_ids), dtype=torch.bool)
            mask = [
                bool(set(self._slot_defs.get(nid, {}).keys()) & query_attr_keys)
                for nid in self.node_ids
            ]
            return torch.tensor(mask, dtype=torch.bool)

        def _contributes_bias(self, open_nodes: Set[str]) -> torch.Tensor:
            bias = torch.zeros(len(self.node_ids))
            for i, nid in enumerate(self.node_ids):
                for src in self._relation_graph.get(nid, {}).get("inherits_from", []):
                    n = self._gate.state.nodes.get(src)
                    if n and n.lock:
                        bias[i] += 0.5
                        break
            return bias

        def forward(
            self,
            input_ids: torch.Tensor,  # [B, T]
            axis_ids: torch.Tensor | None = None,  # [B, T] int 0-6
            query_attr_keys: Set[str] | None = None,
            l1_grounded: Set[int] | None = None,
            confidence_scores: Dict[str, float] | None = None,
        ) -> Dict[str, Any]:
            B, T = input_ids.shape
            device = input_ids.device

            if axis_ids is None:
                axis_ids_np = SixW1HRouter.default_axis_ids(B, T)
            else:
                axis_ids_np = axis_ids.cpu().numpy().astype(np.int64)

            if l1_grounded is None:
                l1_grounded = SixW1HRouter.all_l1_grounded()

            pos = torch.arange(T, device=device)
            x = self.drop(self.embed(input_ids) + self.pos(pos))

            if confidence_scores:
                for nid, score in confidence_scores.items():
                    self._gate.process_hop(
                        nid, score, relation_graph=self._relation_graph
                    )

            gate_mask = torch.tensor(
                self._gate.open_mask(self.node_ids), dtype=torch.bool, device=device
            )

            attr_mask = self._attribute_mask(query_attr_keys or set()).to(device)

            attn_w_device = self.attn_tensors.cpu().numpy()
            cand_mask_np, axis_bias_np = self._router.route(
                axis_ids_np, attn_w_device, gate_mask.cpu().numpy(), l1_grounded
            )
            cand_mask = torch.from_numpy(cand_mask_np).to(device)
            axis_bias = torch.from_numpy(axis_bias_np).to(device)

            final_mask = attr_mask & cand_mask

            # Limit to top_k_nodes
            n_cand = final_mask.sum().item()
            if n_cand > self.cfg.top_k_nodes:
                indices = torch.where(final_mask)[0]
                sel = indices[
                    torch.randperm(len(indices), device=device)[: self.cfg.top_k_nodes]
                ]
                limited = torch.zeros_like(final_mask)
                limited[sel] = True
                final_mask = limited

            cand_idx = torch.where(final_mask)[0]
            node_hvs_cand = self.node_hvs[cand_idx]
            gate_cand = gate_mask[cand_idx]
            axis_bias_cand = axis_bias[:, :, cand_idx]

            open_set = {
                nid for nid in self.node_ids if self._gate.state.is_open(nid)
            }
            contrib_bias = self._contributes_bias(open_set)[cand_idx].to(device)

            for layer in self.layers:
                x = layer(x, node_hvs_cand, axis_bias_cand, gate_cand, contrib_bias)

            logits = self.lm_head(self.norm_out(x))

            return {
                "logits": logits,
                "n_candidates": int(len(cand_idx)),
                "gate_snapshot": self._gate.state.snapshot(),
            }

        def generate(
            self,
            prompt_ids: torch.Tensor,
            max_new_tokens: int = 64,
            temperature: float = 1.0,
            top_k: int = 50,
            axis_ids: torch.Tensor | None = None,
            l1_grounded: Set[int] | None = None,
            query_attr_keys: Set[str] | None = None,
        ) -> torch.Tensor:
            self.eval()
            with torch.no_grad():
                ids = prompt_ids.clone()
                for _ in range(max_new_tokens):
                    crop = ids[:, -self.cfg.max_seq_len :]
                    ax = (
                        axis_ids[:, -crop.size(1) :]
                        if axis_ids is not None
                        else None
                    )
                    out = self.forward(crop, ax, query_attr_keys, l1_grounded)
                    logits = out["logits"][:, -1, :] / max(temperature, 1e-8)
                    if top_k > 0:
                        v, _ = logits.topk(top_k)
                        logits[logits < v[:, -1:]] = float("-inf")
                    next_t = torch.multinomial(F.softmax(logits, dim=-1), 1)
                    ids = torch.cat([ids, next_t], dim=1)
                    if axis_ids is not None:
                        axis_ids = torch.cat(
                            [
                                axis_ids,
                                torch.zeros(
                                    axis_ids.size(0), 1,
                                    dtype=torch.long, device=ids.device,
                                ),
                            ],
                            dim=1,
                        )
            return ids

        def num_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

else:
    # Stub for when torch is not available
    class TaxonomyGPT:  # type: ignore[no-redef]
        Config = TaxonomyGPTConfig

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "torch is required for TaxonomyGPT. Install with: pip install torch"
            )
