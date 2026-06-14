"""
HumGPTConfig — HuggingFace-compatible configuration for HUM-GPT.

Follows the transformers "add a new model" cookiecutter template pattern:
  configuration_{{modelname}}.py with PretrainedConfig subclass.

Usage:
    from magi.config.configuration import HumGPTConfig

    config = HumGPTConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_compartments=8,
        moe_router_top_k=2,
    )
    config.save_pretrained("path/to/save")
    loaded = HumGPTConfig.from_pretrained("path/to/save")
"""

from __future__ import annotations

from typing import List, Optional

from transformers.configuration_utils import PretrainedConfig


class HumGPTConfig(PretrainedConfig):
    """
    Configuration class for HUM-GPT — Hippocampal Unified Memory Transformer.

    Args:
        vocab_size: Vocabulary size (default: 32000 for tokenizer compatibility).
        hidden_size: Dimensionality of the hidden states.
        num_hidden_layers: Number of transformer layers.
        num_attention_heads: Number of attention heads.
        intermediate_size: Dimensionality of the FFN intermediate layer.
        hidden_act: Activation function for hidden layers.
        max_position_embeddings: Maximum sequence length.
        initializer_range: Standard deviation for weight initialization.
        layer_norm_eps: Epsilon for layer normalization.
        use_cache: Whether to use past key-value caching.
        dropout: Dropout probability for attention and hidden layers.

        # MoE-specific
        num_compartments: Number of brain compartment experts (default: 8).
        active_compartments: List of compartment names active at start.
        moe_router_top_k: Number of experts selected per token.
        moe_aux_loss_coef: Coefficient for load balancing auxiliary loss.

        # Taxonomy-specific
        num_taxonomy_nodes: Number of frozen taxonomy nodes (default: 435).
        taxonomy_node_dim: Dimensionality of taxonomy HD vectors (default: 10000).
        taxonomy_top_k_nodes: Max taxonomy nodes in cross-attention per forward.

        # Curriculum
        curriculum_level: Starting developmental level (0-5).

        # Trust gating
        trust_threshold_green: Confidence threshold for GREEN gate.
        trust_threshold_yellow: Confidence threshold for YELLOW gate.
        trust_lambda: Decay factor for trust weight accumulation.
        trust_alpha: Learning rate for trust weight updates.

        # Differential mode
        use_differential_mode: Enable predictive coding surprise tracking.
        surprise_threshold: Surprise level triggering trust re-evaluation.
        prior_decay: EMA decay for prior store updates.

        # Memory
        episodic_store_capacity: Max patterns in episodic store.
        replay_buffer_size: Max entries in replay buffer.
        rem_phase_ratio: Fraction of replay devoted to REM (creative).
        nrem_phase_ratio: Fraction of replay devoted to NREM (schema).
    """

    model_type = "hum_gpt"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        # ── Standard HF params ──
        vocab_size: int = 32000,
        hidden_size: int = 256,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 8,
        intermediate_size: int = 1024,
        hidden_act: str = "gelu",
        max_position_embeddings: int = 512,
        initializer_range: float = 0.02,
        layer_norm_eps: float = 1e-5,
        use_cache: bool = True,
        dropout: float = 0.1,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        # ── MoE-specific ──
        num_compartments: int = 8,
        active_compartments: Optional[List[str]] = None,
        moe_router_top_k: int = 2,
        moe_aux_loss_coef: float = 0.01,
        # ── Taxonomy-specific ──
        num_taxonomy_nodes: int = 435,
        taxonomy_node_dim: int = 10000,
        taxonomy_top_k_nodes: int = 32,
        # ── Curriculum ──
        curriculum_level: int = 0,
        # ── Trust gating ──
        trust_threshold_green: float = 0.65,
        trust_threshold_yellow: float = 0.35,
        trust_lambda: float = 0.90,
        trust_alpha: float = 0.35,
        # ── Differential mode ──
        use_differential_mode: bool = False,
        surprise_threshold: float = 0.3,
        prior_decay: float = 0.95,
        # ── Memory ──
        episodic_store_capacity: int = 10000,
        replay_buffer_size: int = 1000,
        rem_phase_ratio: float = 0.3,
        nrem_phase_ratio: float = 0.7,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        # Standard HF
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.use_cache = use_cache
        self.dropout = dropout

        # MoE
        self.num_compartments = num_compartments
        self.active_compartments = active_compartments or [
            "brainstem", "occipital", "thalamus"
        ]
        self.moe_router_top_k = moe_router_top_k
        self.moe_aux_loss_coef = moe_aux_loss_coef

        # Taxonomy
        self.num_taxonomy_nodes = num_taxonomy_nodes
        self.taxonomy_node_dim = taxonomy_node_dim
        self.taxonomy_top_k_nodes = taxonomy_top_k_nodes

        # Curriculum
        self.curriculum_level = curriculum_level

        # Trust
        self.trust_threshold_green = trust_threshold_green
        self.trust_threshold_yellow = trust_threshold_yellow
        self.trust_lambda = trust_lambda
        self.trust_alpha = trust_alpha

        # Differential
        self.use_differential_mode = use_differential_mode
        self.surprise_threshold = surprise_threshold
        self.prior_decay = prior_decay

        # Memory
        self.episodic_store_capacity = episodic_store_capacity
        self.replay_buffer_size = replay_buffer_size
        self.rem_phase_ratio = rem_phase_ratio
        self.nrem_phase_ratio = nrem_phase_ratio

    def to_dict(self) -> dict:
        """Override to include all custom fields in serialization."""
        output = super().to_dict()
        # Custom fields are already included by PretrainedConfig.to_dict()
        # since they are set as attributes in __init__
        return output


# ── Preset factories ─────────────────────────────────────────────────────────


def config_tiny() -> HumGPTConfig:
    """Tiny preset (~18M params) for fast iteration and testing."""
    return HumGPTConfig(
        vocab_size=4096,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
        intermediate_size=1024,
        num_compartments=8,
        moe_router_top_k=2,
        num_taxonomy_nodes=435,
        taxonomy_top_k_nodes=32,
    )


def config_small() -> HumGPTConfig:
    """Small preset (~50M params) for development and ablation."""
    return HumGPTConfig(
        vocab_size=8192,
        hidden_size=512,
        num_hidden_layers=8,
        num_attention_heads=8,
        intermediate_size=2048,
        num_compartments=8,
        moe_router_top_k=2,
        num_taxonomy_nodes=435,
        taxonomy_top_k_nodes=64,
    )


def config_base() -> HumGPTConfig:
    """Base preset (~150M params) for full training runs."""
    return HumGPTConfig(
        vocab_size=32000,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        num_compartments=8,
        moe_router_top_k=3,
        num_taxonomy_nodes=435,
        taxonomy_top_k_nodes=128,
    )
