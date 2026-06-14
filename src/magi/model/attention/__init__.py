"""Attention modules — interrogative, connectome, taxonomy cross-attention."""

from magi.model.attention.interrogative_attention import InterrogativeAttention
from magi.model.attention.connectome_attention import ConnectomeAttention
from magi.model.attention.taxonomy_cross_attention import TaxonomyCrossAttention

__all__ = [
    "InterrogativeAttention",
    "ConnectomeAttention",
    "TaxonomyCrossAttention",
]
