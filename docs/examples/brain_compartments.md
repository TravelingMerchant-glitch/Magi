# Brain Compartment Examples

Standalone Python examples for each of the 8 brain compartment expert modules used in the Brain-Compartment MoE variant (`magi.variants.brain_moe`).

These examples are extracted from `legacy/src_000/magi/human_cognitive_template.py` and adapted for clarity. Each compartment is a distinct `nn.Module` subclass — they are **not** interchangeable FFNs.

---

## 1. BrainstemExpert — Autonomic Regulation

**Role:** Positional encoding, epoch embedding, temperature and dropout scheduling, circadian phase modulation.

**Primary axis:** (autonomic — always active)

```python
import torch
import torch.nn as nn

class BrainstemExpert(nn.Module):
    def __init__(self, hidden_dim: int = 256, max_seq_len: int = 512, n_epochs: int = 13):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        self.epoch_embedding = nn.Embedding(n_epochs, hidden_dim)
        self.base_temperature = nn.Parameter(torch.tensor(0.7))
        self.dropout_scheduler = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, epoch_idx: int = 0):
        # x: [B, T, H]
        B, T, H = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)                    # [1, T, H]
        epoch_emb = self.epoch_embedding(
            torch.tensor([epoch_idx], device=x.device)
        ).unsqueeze(1)                                              # [1, 1, H]
        temp = torch.sigmoid(self.base_temperature) * 2.0           # ~[0, 2]
        drop = torch.sigmoid(self.dropout_scheduler) * 0.5          # ~[0, 0.5]
        return x + pos_emb + epoch_emb, temp.item(), drop.item()

# Usage:
expert = BrainstemExpert(256, 512)
x = torch.randn(2, 10, 256)  # [B=2, T=10, H=256]
x_out, temperature, dropout = expert(x, epoch_idx=0)
print(f"Output: {x_out.shape}, temp={temperature:.2f}, drop={dropout:.2f}")
# Output: torch.Size([2, 10, 256]), temp=1.34, drop=0.12
```

---

## 2. OccipitalExpert — Token Embedding & Input Projection

**Role:** Maps token IDs to hidden states. WHAT/WHO → Q (query vectors).

**Primary axis:** WHAT (L1)

```python
class OccipitalExpert(nn.Module):
    def __init__(self, vocab_size: int = 50000, embed_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Linear(embed_dim, hidden_dim) if embed_dim != hidden_dim else nn.Identity()

    def forward(self, token_ids: torch.Tensor):
        # token_ids: [B, T] int
        return self.proj(self.token_embedding(token_ids))  # [B, T, H]

# Usage:
expert = OccipitalExpert(50000, 256, 256)
ids = torch.randint(0, 50000, (2, 16))
out = expert(ids)  # [2, 16, 256]
```

---

## 3. ThalamicRelay — Priority Gating & Sensory Relay

**Role:** Receives all compartment outputs and computes priority weights. Combines learned projection with homeostatic drives. Computes doubt from token confidence.

**Primary axis:** WHAT (L1 — gate)

```python
class ThalamicRelay(nn.Module):
    def __init__(self, hidden_dim: int = 256, n_compartments: int = 8):
        super().__init__()
        self.priority_proj = nn.Linear(hidden_dim, n_compartments)
        self.homeostatic_drives = nn.Parameter(torch.ones(n_compartments) * 0.5)

    def compute_doubt(self, token_confidence: float, doubt_baseline: float = 0.5) -> float:
        """Blend domain baseline with current token confidence."""
        return 0.7 * doubt_baseline + 0.3 * (1.0 - token_confidence)

    def forward(self, compartment_outputs: dict):
        # compartment_outputs: {CompartmentID: [B, T, H]}
        keys = list(compartment_outputs.keys())
        tensors = torch.stack(
            [compartment_outputs[k].mean(dim=(1, 2)) for k in keys], dim=-1
        )  # [B, n_active]
        # Compute global priority from mean representation
        global_rep = compartment_outputs[keys[0]].mean(dim=1).mean(dim=0)  # [H]
        priorities = torch.sigmoid(
            self.priority_proj(global_rep) + self.homeostatic_drives
        )
        return priorities  # [n_compartments]

# Usage:
relay = ThalamicRelay(256, 8)
outputs = {
    "brainstem": torch.randn(2, 10, 256),
    "occipital": torch.randn(2, 10, 256),
}
priorities = relay(outputs)  # [8] — one weight per compartment
doubt = relay.compute_doubt(token_confidence=0.8, doubt_baseline=0.3)
print(f"Doubt: {doubt:.3f}")
# Doubt: 0.270
```

---

## 4. ParietalExpert — Taxonomy Cross-Attention

**Role:** Cross-attention to MAG taxonomy nodes with domain attribution masking. WHERE/WHICH → K (key vectors).

**Primary axis:** WHERE (L1)

```python
class ParietalExpert(nn.Module):
    def __init__(self, hidden_dim: int = 256, n_heads: int = 4,
                 domain_mask: torch.Tensor = None,   # [N] bool
                 node_hvs: torch.Tensor = None,       # [N, H]
                 dropout: float = 0.1):
        super().__init__()
        self.register_buffer('domain_mask', domain_mask)
        self.register_buffer('node_hvs', node_hvs)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: [B, T, H]
        B, T, H = x.shape
        N, D = self.node_hvs.shape
        node_hvs_expanded = self.node_hvs.unsqueeze(0).expand(B, -1, -1)  # [B, N, H]
        key_padding_mask = ~self.domain_mask.unsqueeze(0).expand(B, -1)    # True=ignore
        attn_out, _ = self.cross_attn(x, node_hvs_expanded, node_hvs_expanded,
                                       key_padding_mask=key_padding_mask)
        return self.norm(x + self.dropout(attn_out))

# Usage:
N_nodes = 387
domain_mask = torch.ones(N_nodes, dtype=torch.bool)       # full access
node_hvs = torch.randn(N_nodes, 256) * 0.02
expert = ParietalExpert(256, 4, domain_mask, node_hvs)
x = torch.randn(2, 10, 256)
out = expert(x)  # [2, 10, 256] — taxonomy-attended representation
```

---

## 5. TemporalExpert — Pattern Store & Retrieval

**Role:** Long-term memory with a key-value vector store. WHEN → V (value vectors), episodic index.

**Primary axis:** WHEN (L1)

```python
class TemporalExpert(nn.Module):
    def __init__(self, hidden_dim: int = 256, pattern_store_size: int = 10000):
        super().__init__()
        self.register_buffer('pattern_keys', torch.randn(pattern_store_size, hidden_dim) * 0.02)
        self.register_buffer('pattern_values', torch.zeros(pattern_store_size, hidden_dim))
        self.register_buffer('pattern_logits', torch.zeros(pattern_store_size, 1))
        self.pattern_usage = nn.Parameter(torch.zeros(pattern_store_size))
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def retrieve(self, query: torch.Tensor, top_k: int = 5):
        # query: [B, H]
        q = self.query_proj(query)                                  # [B, H]
        scores = torch.cosine_similarity(
            q.unsqueeze(1),                                         # [B, 1, H]
            self.pattern_keys.unsqueeze(0),                         # [1, N, H]
            dim=-1
        )                                                            # [B, N]
        topk_scores, topk_idx = torch.topk(scores, top_k, dim=-1)
        retrieved = self.pattern_values[topk_idx]                    # [B, K, H]
        return retrieved, topk_scores

    def forward(self, x: torch.Tensor):
        # x: [B, T, H]
        B, T, H = x.shape
        query = x[:, -1, :]                                         # last token
        retrieved, _ = self.retrieve(query, top_k=5)
        memory_context = retrieved.mean(dim=1).unsqueeze(1).expand(-1, T, -1)
        return self.norm(x + memory_context), _

# Usage:
expert = TemporalExpert(256, 10000)
x = torch.randn(2, 10, 256)
out, scores = expert(x)  # [2, 10, 256], [2, 5]
```

---

## 6. LimbicExpert — Emotional Modulation

**Role:** Produces valence, arousal, and urgency signals. WHY → emotional weighting.

**Primary axis:** WHY (L2 — gated by WHAT + WHERE)

```python
class LimbicExpert(nn.Module):
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.value_proj = nn.Linear(hidden_dim, 3)  # → valence, arousal, urgency

    def forward(self, x: torch.Tensor):
        # x: [B, T, H] or [B, H]
        rep = x[:, -1, :] if x.dim() == 3 else x     # [B, H]
        vau = torch.sigmoid(self.value_proj(rep))     # [B, 3]
        return {
            'valence': vau[:, 0],                     # [B] positive/negative
            'arousal': vau[:, 1],                     # [B] calm/excited
            'urgency': vau[:, 2],                     # [B] exploration vs exploitation
        }

# Usage:
expert = LimbicExpert(256)
x = torch.randn(2, 10, 256)
signals = expert(x)
print({k: f"{v.shape} ({v[0].item():.2f})" for k, v in signals.items()})
# {'valence': 'torch.Size([2]) (0.52)', 'arousal': 'torch.Size([2]) (0.48)', ...}
```

---

## 7. FrontalRouter — Connectome-Gated Cross-Compartment Attention

**Role:** Executive function — routes information between compartments. Uses SC/FC connectome matrices with learnable bias as a gating mask. HOW (plan).

**Primary axis:** HOW (L2 — gated by WHAT + WHEN)

```python
class FrontalRouter(nn.Module):
    def __init__(self, hidden_dim: int = 256, n_heads: int = 4,
                 n_compartments: int = 8, dropout: float = 0.1):
        super().__init__()
        self.n_compartments = n_compartments
        # Learnable connectome modulation
        self.sc_bias = nn.Parameter(torch.zeros(n_compartments, n_compartments))
        self.fc_bias = nn.Parameter(torch.zeros(n_compartments, n_compartments))
        # Gate projection
        self.gate_proj = nn.Linear(hidden_dim, n_compartments)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def get_effective_connectivity(self):
        """Return [C, C] connectivity matrix bounded [0, 1]."""
        # With no SC/FC data, default to random initialization
        sc = torch.randn(self.n_compartments, self.n_compartments) * 0.01 + self.sc_bias
        fc = torch.randn(self.n_compartments, self.n_compartments) * 0.01 + self.fc_bias
        return torch.sigmoid((sc + fc) / 2.0)

    def forward(self, compartment_states, query_compartment_idx=0):
        """
        compartment_states: dict[CompartmentID → [B, H]]
        Returns context vector for the query compartment.
        """
        keys = list(compartment_states.keys())
        kv_tensor = torch.stack([compartment_states[k] for k in keys], dim=1)  # [B, C, H]
        q = compartment_states[keys[query_compartment_idx]].unsqueeze(1)        # [B, 1, H]

        effective_conn = self.get_effective_connectivity()
        conn_mask = effective_conn[query_compartment_idx]                       # [C]
        key_padding_mask = (conn_mask < 0.2).unsqueeze(0)                       # True=ignore

        attn_out, _ = self.cross_attn(q, kv_tensor, kv_tensor,
                                       key_padding_mask=key_padding_mask)
        return self.norm(q.squeeze(1) + attn_out.squeeze(1))                    # [B, H]

# Usage:
router = FrontalRouter(256, 4, 8)
states = {f"comp_{i}": torch.randn(2, 256) for i in range(3)}
ctx = router(states, query_compartment_idx=0)  # [2, 256]
```

---

## 8. CerebellarExpert — Refinement & Smoothing

**Role:** Fast balance loop smoothing. Post-processes motor bus output. HOW (refine).

**Primary axis:** HOW (L2)

```python
class CerebellarExpert(nn.Module):
    def __init__(self, hidden_dim: int = 256):
        super().__init__()
        self.smoother = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [B, H] → [B, 1, H]
        return self.norm(x + self.smoother(x))

# Usage:
expert = CerebellarExpert(256)
fused = torch.randn(2, 256)
refined = expert(fused)  # [2, 256]
```

---

## Putting It All Together: The 9-Compartment Pipeline

The forward pass follows this sequence:

```
1. OccipitalExpert    → token_ids [B,T] → token_emb [B,T,H]
2. BrainstemExpert    → token_emb       → x [B,T,H] + temp + dropout
3. (MAG injection)    → x[0] += mag_embedding
4. [if active] ParietalExpert → x → taxonomy-attended [B,T,H]
5. [if active] TemporalExpert → x → memory-augmented [B,T,H]
6. [if active] LimbicExpert   → x → {valence, arousal, urgency}
7. ThalamicRelay      → all outputs → priority weights [C]
8. MotorSignalBus     → mean pool + fuse → fused [B,H]
9. [if active] CerebellarExpert → fused → refined [B,H]
10. DPMGatedOutput    → fused → logits [B,V] + mode_probs [B,3]
11. Sample (D or P mode) → next_token [B,1]
```

The **developmental curriculum** controls which compartments are active:
- **Level 0**: Brainstem + Occipital + Thalamus + MotorBus (foundational)
- **Level 1**: + Parietal + Frontal (spatial binding)
- **Level 2**: + Temporal + Limbic (episodic + emotional)
- **Level 3**: + Cerebellum (refinement)

---

## Running the Full Model

```python
from magi.variants.brain_moe import make_default_model, MoEConfig

# Build with default config (~25M params)
cfg = MoEConfig(vocab_size=50000, hidden_dim=256, n_heads=4)
model = make_default_model(cfg)

print(f"Parameters: {model.num_parameters():,}")
print(f"Active compartments: {[c.value for c, a in model.active_compartments.items() if a]}")

# Forward pass
token_ids = torch.randint(0, 50000, (2, 16))
logits = model(token_ids, epoch_idx=0)  # [2, 50000]

# Advance development
model.develop_to_level(2)
print(f"After advance: {[c.value for c, a in model.active_compartments.items() if a]}")

# Generate
generated, coaching, modes = model.generate(token_ids[:, :4], max_new_tokens=20)
print(f"Generated: {generated.shape}, coaching signals: {len(coaching)}")
```
