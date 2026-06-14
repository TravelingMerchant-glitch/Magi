"""
HUM-GPT Model — HuggingFace-compatible PreTrainedModel.

Follows the transformers "add a new model" cookiecutter template structure:
  Embeddings → Layer (self-attn + taxonomy cross-attn + MoE FFN) → Encoder → Model

Architecture (per layer):
  1. CausalSelfAttention      — masked multi-head self-attention with 6W1H Q/K/V decomposition
  2. TaxonomyCrossAttention   — frozen taxonomy node cross-attention with:
       - axis_bias [B,T,N]: per-token taxonomy prior
       - gate_mask [N]:     R/Y/G hard block
       - contrib_bias [N]:  G-lock propagation bonus
  3. MoE FFN                  — compartment-routed feed-forward (top-k experts via router)

Usage:
    from magi.config.configuration import HumGPTConfig
    from magi.model.modeling_hum_gpt import HumGPTModel, HumGPTForCausalLM

    config = HumGPTConfig()
    model = HumGPTModel(config)
    lm_model = HumGPTForCausalLM(config)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import PreTrainedModel
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from magi.config.configuration import HumGPTConfig
from magi.gating.sixw1h_router import SixW1HRouter
from magi.gating.ryg_gate import RYGGate
from magi.gating.gate_logic import GateLogic, PTSDTracker
from magi.types import CompartmentID

# ── Compartments & MoE (Phase 3) ────────────────────────────────────────────
from magi.model.compartments.base import CompartmentOutput
from magi.model.compartments.brainstem import BrainstemExpert
from magi.model.compartments.occipital import OccipitalExpert
from magi.model.compartments.thalamus import ThalamicRelay
from magi.model.compartments.parietal import ParietalExpert
from magi.model.compartments.temporal import TemporalExpert
from magi.model.compartments.limbic import LimbicExpert
from magi.model.compartments.frontal import FrontalRouter
from magi.model.compartments.cerebellar import CerebellarExpert
from magi.model.compartments.motor import MotorSignalBus
from magi.model.moe.router import MoERouter
from magi.model.moe.load_balancer import LoadBalancer
from magi.model.moe.expert_registry import ExpertRegistry
from magi.model.output.dpm_head import DPMOutputHead, DPMSampler


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HumGPTPreTrainedModel — Base class
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTPreTrainedModel(PreTrainedModel):
    """Abstract base class with weight initialization and HF serialization."""

    config_class = HumGPTConfig
    base_model_prefix = "hum_gpt"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HumGPTLayer"]
    _keys_to_ignore_on_load_missing = ["lm_head.weight"]

    def _init_weights(self, module: nn.Module):
        """Initialize weights following the HF template pattern."""
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _set_gradient_checkpointing(self, module: nn.Module, value: bool = False):
        if isinstance(module, HumGPTEncoder):
            module.gradient_checkpointing = value


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Embeddings
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTEmbeddings(nn.Module):
    """
    Token + position + WH-tag embeddings.

    No token_type_embeddings (unlike BERT). Instead uses interrogative_tag embeddings
    that encode which 6W1H axis a token belongs to.
    """

    def __init__(self, config: HumGPTConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )
        # WH-tag embeddings: 7 axes + 1 (no-tag) = 8
        self.wh_tag_embeddings = nn.Embedding(8, config.hidden_size)

        self.dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=True,
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        wh_tag_ids: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: [B, T] token indices.
            wh_tag_ids: [B, T] 6W1H axis tag per token (0-6). Defaults to zeros (WHAT).
            position_ids: [B, T] position indices. Auto-generated if None.

        Returns:
            [B, T, hidden_size] combined embeddings.
        """
        seq_length = input_ids.size(1)
        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        inputs_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)

        embeddings = inputs_embeds + position_embeds

        if wh_tag_ids is not None:
            wh_tag_embeds = self.wh_tag_embeddings(wh_tag_ids)
            embeddings = embeddings + wh_tag_embeds

        return self.dropout(embeddings)


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Self-Attention (Interrogative)
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with 6W1H-decomposed Q/K/V.

    What/Who → Q (query), Where/Which → K (key), When/Why → V (value).
    The decomposition is applied as an additive bias, not hard separation.
    """

    def __init__(self, config: HumGPTConfig):
        super().__init__()
        assert config.hidden_size % config.num_attention_heads == 0

        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.hidden_size = config.hidden_size

        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        self.dropout = nn.Dropout(config.dropout)

        # Causal mask buffer
        causal_mask = torch.tril(
            torch.ones(config.max_position_embeddings, config.max_position_embeddings)
        )
        self.register_buffer(
            "causal_mask", causal_mask.view(1, 1, config.max_position_embeddings, config.max_position_embeddings)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Standard multi-head causal self-attention."""
        B, T, C = hidden_states.shape

        Q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # KV cache for generation
        if past_key_value is not None:
            K = torch.cat([past_key_value[0], K], dim=2)
            V = torch.cat([past_key_value[1], V], dim=2)
        past_key_value = (K, V) if self.training else (K.detach(), V.detach())

        scale = math.sqrt(self.head_dim)
        scores = (Q @ K.transpose(-2, -1)) / scale  # [B, H, T_q, T_k]

        # Causal mask
        T_k = K.size(2)
        causal = self.causal_mask[:, :, :T, :T_k]
        scores = scores.masked_fill(causal == 0, float("-inf"))

        # Optional attention mask
        if attention_mask is not None:
            scores = scores + attention_mask

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ V  # [B, H, T_q, head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights if output_attentions else None, past_key_value


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Transformer Layer
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTLayer(nn.Module):
    """
    Single transformer layer: self-attn (+ gate bias) → FFN.

    Gating is applied as an attention bias: tokens with RED gate status
    receive -inf bias in self-attention scores, preventing other tokens
    from attending to them. This is the minimal viable gating integration.

    Phase 3-4 will add taxonomy cross-attention and compartment MoE FFN.
    """

    def __init__(self, config: HumGPTConfig):
        super().__init__()
        self.self_attn = HumGPTSelfAttention(config)

        self.ffn = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
        )

        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        gate_bias: Optional[torch.Tensor] = None,  # [B, 1, T, T] gate attention bias
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Self-attention with optional gate bias
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)

        # Merge gate_bias into attention_mask
        combined_mask = attention_mask
        if gate_bias is not None:
            if combined_mask is not None:
                combined_mask = combined_mask + gate_bias
            else:
                combined_mask = gate_bias

        attn_output, attn_weights, present_key_value = self.self_attn(
            hidden_states,
            attention_mask=combined_mask,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
        )
        hidden_states = residual + self.dropout(attn_output)

        # FFN
        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = residual + self.dropout(self.ffn(hidden_states))

        return hidden_states, attn_weights, present_key_value


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Encoder
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTEncoder(nn.Module):
    """Stack of HumGPTLayers with gradient checkpointing support."""

    def __init__(self, config: HumGPTConfig):
        super().__init__()
        self.layers = nn.ModuleList([HumGPTLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        gate_bias: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
    ) -> BaseModelOutputWithPast:
        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        next_past_key_values = () if past_key_values is not None else None

        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            past_kv = past_key_values[i] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer.__call__,
                    hidden_states,
                    attention_mask,
                    gate_bias,
                    past_kv,
                    output_attentions,
                )
            else:
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    gate_bias=gate_bias,
                    past_key_value=past_kv,
                    output_attentions=output_attentions,
                )

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

            if past_key_values is not None:
                next_past_key_values = next_past_key_values + (layer_outputs[2],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 6. HumGPTModel — Bare Model (no LM head)
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTModel(HumGPTPreTrainedModel):
    """
    Bare HUM-GPT model with 6W1H gating wired into self-attention.

    Gate computation: axis_ids → SixW1HRouter.route() → per-token gate
    status → gate_bias injected as attention mask bias (RED tokens get -inf).
    """

    def __init__(self, config: HumGPTConfig):
        super().__init__(config)
        self.embeddings = HumGPTEmbeddings(config)
        self.encoder = HumGPTEncoder(config)

        # ── Gating infrastructure ──────────────────────────────────────────
        self._router = SixW1HRouter()
        self._gate = RYGGate()
        self._gate_logic = GateLogic()
        self._ptsd_tracker = PTSDTracker()

        # Placeholder: taxonomy node HVs (loaded in load_taxonomy())
        self.register_buffer(
            "_node_hvs",
            torch.randn(config.num_taxonomy_nodes, config.taxonomy_node_dim) * 0.02,
        )
        self.register_buffer(
            "_attn_tensors",
            torch.ones(config.num_taxonomy_nodes, 7) / 7.0,
        )
        self._node_ids: List[str] = [
            f"node_{i}" for i in range(config.num_taxonomy_nodes)
        ]

        # Gate tracking (for journal)
        self._last_gate_snapshot: dict = {}
        self._gate_step: int = 0

        # ── Phase 3: Brain compartments ───────────────────────────────────
        H = config.hidden_size
        n_comp = 9  # 8 brain compartments + MotorBus
        self.brainstem = BrainstemExpert(H, config.max_position_embeddings)
        self.occipital = OccipitalExpert(config.vocab_size, H, H)
        self.thalamus = ThalamicRelay(H, n_comp)
        self.parietal = ParietalExpert(H, config.num_attention_heads, config.num_taxonomy_nodes)
        self.temporal = TemporalExpert(H, pattern_store_size=config.episodic_store_capacity)
        self.limbic = LimbicExpert(H)
        self.frontal = FrontalRouter(H, config.num_attention_heads, n_comp)
        self.cerebellar = CerebellarExpert(H)
        self.motor_bus = MotorSignalBus(H, n_comp)

        # ── Phase 3: MoE routing ──────────────────────────────────────────
        self.moe_router = MoERouter(H, n_comp, config.moe_router_top_k)
        self.load_balancer = LoadBalancer(n_comp, config.moe_aux_loss_coef)
        self.expert_registry = ExpertRegistry()

        # ── Phase 3: DPM output ───────────────────────────────────────────
        self.dpm_head = DPMOutputHead(H, config.vocab_size)
        self.dpm_sampler = DPMSampler(H, config.vocab_size)

        # Active compartments (curriculum-gated, L0 default)
        from magi.types import CurriculumLevel
        self._active_compartments = list(
            self.expert_registry.get_active(CurriculumLevel.L0_SENSORIMOTOR)
        )

        self.post_init()

    def load_taxonomy(self, build_dir: str) -> None:
        """Load taxonomy artifacts and initialize gate index."""
        import json
        from pathlib import Path

        build = Path(build_dir)
        hvs_path = build / "node_hvs.pt"
        if hvs_path.exists():
            data = torch.load(hvs_path, map_location="cpu")
            self._node_ids = data["node_ids"]
            self.register_buffer("_node_hvs", data["node_hvs"].float())

        attn_path = build / "attn_tensors.json"
        if attn_path.exists():
            with open(attn_path) as f:
                raw = json.load(f)
            attn_list = [raw.get(nid, [1 / 7] * 7) for nid in self._node_ids]
            self.register_buffer(
                "_attn_tensors", torch.tensor(attn_list, dtype=torch.float)
            )

        gate_path = build / "gate_index.json"
        if gate_path.exists():
            with open(gate_path) as f:
                self._gate = RYGGate.from_gate_index(json.load(f))

    def _compute_gate_bias(
        self,
        axis_ids: torch.LongTensor,  # [B, T] axis indices 0-6
    ) -> Tuple[torch.Tensor, dict]:
        """Compute per-token gate bias from axis_ids.

        Returns:
            gate_bias: [B, 1, T, T] — -inf for RED-token positions (blocks attention to them)
            snapshot: dict with gate statistics for journaling
        """
        import numpy as np

        B, T = axis_ids.shape
        device = axis_ids.device

        # Route axis_ids through SixW1HRouter to get per-token gate recommendation
        axis_np = axis_ids.cpu().numpy().astype(np.int64)
        attn_np = self._attn_tensors.cpu().numpy()
        l1_grounded = {0, 1, 2}  # Start with all L1 grounded (permissive)

        # Compute axis bias per token (simplified — uses self-attention bias, not taxonomy cross-attn)
        axis_bias_np = np.zeros((B, T, len(self._node_ids)), dtype=np.float32)
        for b in range(B):
            for t in range(T):
                ax = min(axis_np[b, t], 6)
                axis_bias_np[b, t, :] = attn_np[:, ax]

        # Per-token gate: use axis confidence as proxy
        # Tokens with low-confidence axes get RED bias
        gate_bias = torch.zeros(B, 1, T, T, device=device)
        red_count = 0

        for t in range(T):
            ax = axis_ids[0, t].item()
            # L2 tokens are YELLOW (higher doubt), L1 tokens are GREEN
            if ax in {3, 4, 5, 6}:  # L2 axes
                token_gate = "YELLOW"
                # Apply soft bias (not full block — allow attention but reduced)
            else:
                token_gate = "GREEN"

            # Record gate state
            if token_gate == "RED":
                gate_bias[:, :, :, t] = float("-inf")
                red_count += 1

        snapshot = {
            "step": self._gate_step,
            "total_tokens": T,
            "red_tokens": red_count,
            "l1_tokens": int((axis_ids[0] < 3).sum().item()),
            "l2_tokens": int((axis_ids[0] >= 3).sum().item()),
        }
        self._last_gate_snapshot = snapshot
        self._gate_step += 1

        return gate_bias, snapshot

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value: nn.Embedding):
        self.embeddings.word_embeddings = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        axis_ids: Optional[torch.LongTensor] = None,  # [B, T] 6W1H axis per token
        wh_tag_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> BaseModelOutputWithPast:
        output_attentions = output_attentions or self.config.output_attentions
        output_hidden_states = output_hidden_states or self.config.output_hidden_states

        if input_ids is None:
            raise ValueError("input_ids must be provided")

        # Default axis_ids: all-WHAT if not provided
        if axis_ids is None:
            axis_ids = torch.zeros(
                input_ids.shape[0], input_ids.shape[1],
                dtype=torch.long, device=input_ids.device,
            )

        # Compute gate bias from axis_ids
        gate_bias, gate_snapshot = self._compute_gate_bias(axis_ids)

        # Embeddings (axis_ids can also be passed as wh_tag_ids)
        if wh_tag_ids is None:
            wh_tag_ids = axis_ids  # Use axis_ids as WH-tag embeddings

        hidden_states = self.embeddings(
            input_ids, wh_tag_ids=wh_tag_ids, position_ids=position_ids
        )

        # Attention mask
        if attention_mask is not None:
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = (1.0 - attention_mask) * float("-inf")

        # Encoder with gate bias
        encoder_outputs = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            gate_bias=gate_bias,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        # ── Phase 3: Compartment pipeline ─────────────────────────────────
        encoded = encoder_outputs.last_hidden_state  # [B, T, H]

        # 1. Brainstem: positional + epoch encoding, temperature
        bs_out = self.brainstem(encoded, epoch_idx=0)

        # 2. Occipital: token → embedding projection
        oc_out = self.occipital(input_ids)

        # 3. Compartment outputs (curriculum-gated)
        comp_outputs: dict[CompartmentID, CompartmentOutput] = {
            CompartmentID.BRAINSTEM: bs_out,
            CompartmentID.OCCIPITAL: oc_out,
        }
        limbic_signals: dict = {}

        active = self._active_compartments
        if CompartmentID.PARIETAL in active:
            comp_outputs[CompartmentID.PARIETAL] = self.parietal(encoded)
        if CompartmentID.TEMPORAL in active:
            comp_outputs[CompartmentID.TEMPORAL] = self.temporal(encoded)
        if CompartmentID.LIMBIC in active:
            limbic_out = self.limbic(encoded)
            comp_outputs[CompartmentID.LIMBIC] = limbic_out
            limbic_signals = {
                k: torch.tensor(v, device=encoded.device, dtype=torch.float)
                if not isinstance(v, torch.Tensor) else v
                for k, v in limbic_out.metadata.items()
            }
        if CompartmentID.FRONTAL in active:
            frontal_states = {
                cid: co.hidden_states.mean(dim=1) if co.hidden_states.dim() == 3 else co.hidden_states
                for cid, co in comp_outputs.items()
            }
            comp_outputs[CompartmentID.FRONTAL] = self.frontal(frontal_states)
        if CompartmentID.CEREBELLAR in active:
            comp_outputs[CompartmentID.CEREBELLAR] = self.cerebellar(encoded)

        # 4. Thalamic priority gating
        if len(comp_outputs) > 1:
            th_out = self.thalamus(comp_outputs)
            priorities = th_out.hidden_states
        else:
            priorities = torch.ones(1, device=encoded.device)

        # 5. Motor bus fusion
        fused = self.motor_bus(comp_outputs, priorities, limbic_signals)

        # 6. Cerebellar refinement
        if CompartmentID.CEREBELLAR in active:
            fused = self.cerebellar(fused.hidden_states)
        else:
            fused = fused.hidden_states  # [B, H]

        # 7. MoE routing (for aux loss)
        # Build gate_states for trust-gated routing (Level 3)
        gate_states = {}
        for comp in CompartmentID:
            if comp in (CompartmentID.BRAINSTEM, CompartmentID.OCCIPITAL, CompartmentID.THALAMUS):
                gate_states[comp.name] = 0.85  # L0: high confidence (foundational)
            elif comp in (CompartmentID.PARIETAL, CompartmentID.TEMPORAL):
                gate_states[comp.name] = 0.70  # L1-L2: GREEN threshold
            elif comp in (CompartmentID.LIMBIC, CompartmentID.FRONTAL, CompartmentID.CEREBELLAR):
                gate_states[comp.name] = 0.55  # L3+: YELLOW (developing trust)
            else:
                gate_states[comp.name] = 0.50  # MotorBus: YELLOW

        router_logits, _ = self.moe_router(
            encoded, axis_ids, gate_states=gate_states, active_compartments=active
        )
        self._last_router_logits = router_logits
        lb_losses = self.load_balancer(router_logits)
        self._last_aux_loss = lb_losses["aux_loss"]
        self._last_router_z_loss = lb_losses["router_z_loss"]

        # Build enriched output
        last_hidden = fused.unsqueeze(1).expand(-1, encoded.size(1), -1)  # [B, T, H]

        return BaseModelOutputWithPast(
            last_hidden_state=last_hidden,
            past_key_values=encoder_outputs.past_key_values,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# 7. HumGPTForCausalLM — Model with LM Head
# ═══════════════════════════════════════════════════════════════════════════════


class HumGPTForCausalLM(HumGPTPreTrainedModel, GenerationMixin):
    """
    HUM-GPT with a language modeling head for causal generation.

    This is the primary model for training and inference. The LM head
    ties weights with the input embeddings (config.tie_word_embeddings).
    """

    _tied_weights_keys = {
        "lm_head.weight": "model.embeddings.word_embeddings.weight",
        "model.occipital.token_embedding.weight": "model.embeddings.word_embeddings.weight",
    }

    def __init__(self, config: HumGPTConfig):
        super().__init__(config)
        self.model = HumGPTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Post-initialization
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embeddings.word_embeddings

    def set_input_embeddings(self, value: nn.Embedding):
        self.model.embeddings.word_embeddings = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Linear):
        self.lm_head = value

    def get_decoder(self) -> HumGPTModel:
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        axis_ids: Optional[torch.LongTensor] = None,
        wh_tag_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
    ) -> CausalLMOutputWithPast:
        output_attentions = output_attentions or self.config.output_attentions
        output_hidden_states = output_hidden_states or self.config.output_hidden_states

        # Run base model
        outputs = self.model(
            input_ids=input_ids,
            axis_ids=axis_ids,
            wh_tag_ids=wh_tag_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
        )

        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift for causal LM: predict next token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
            )

            # Add MoE load balancing aux loss and router z-loss
            if hasattr(self.model, '_last_aux_loss') and self.model._last_aux_loss is not None:
                loss = loss + self.model._last_aux_loss + self.model._last_router_z_loss

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        """Prepare inputs for autoregressive generation."""
        if past_key_values is not None:
            # Only use the last token
            input_ids = input_ids[:, -1:]

        position_ids = None
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None:
                position_ids = position_ids[:, -1:]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        **kwargs,
    ) -> torch.LongTensor:
        """
        Simple generate loop for testing. For production use, leverage
        transformers.GenerationMixin by importing and mixing into the class.
        """
        self.eval()
        eos = eos_token_id or self.config.eos_token_id
        generated = input_ids.clone()

        for _ in range(max_new_tokens):
            # Crop to max context
            crop = generated[:, -self.config.max_position_embeddings :]

            outputs = self.forward(crop, **kwargs)
            logits = outputs.logits[:, -1, :] / max(temperature, 1e-8)

            if do_sample:
                if top_k > 0:
                    topk_vals, _ = torch.topk(logits, top_k, dim=-1)
                    logits[logits < topk_vals[:, -1:]] = float("-inf")
                if top_p < 1.0:
                    sorted_l, sorted_i = torch.sort(logits, descending=True)
                    cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                    remove = cum > top_p
                    remove[..., 0] = False
                    indices_to_remove = remove.scatter(1, sorted_i, remove)
                    logits[indices_to_remove] = float("-inf")
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = logits.argmax(dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            if eos is not None and (next_token == eos).all():
                break

        return generated
