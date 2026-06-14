#!/usr/bin/env python3
"""MAGI GPU smoke test — model + one step + generate. Self-contained, no magi imports."""
import time, torch, torch.nn as nn
from transformers import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithCrossAttentions

# ── Config ──
class HumGPTConfig(PretrainedConfig):
    model_type = "hum_gpt"
    def __init__(self, vocab_size=4096, hidden_size=256, num_hidden_layers=4,
                 num_attention_heads=8, intermediate_size=1024,
                 max_position_embeddings=512, dropout=0.1, num_axes=7, **kw):
        super().__init__(**kw)
        for k, v in locals().items():
            if k not in ("self", "kw", "__class__"):
                setattr(self, k, v)

config = HumGPTConfig()

# ── Embeddings (token + position + 6W1H axis tag) ──
class Embed(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.word = nn.Embedding(c.vocab_size, c.hidden_size)
        self.pos  = nn.Embedding(c.max_position_embeddings, c.hidden_size)
        self.wh   = nn.Embedding(c.num_axes, c.hidden_size)
        self.drop = nn.Dropout(c.dropout)
        self.register_buffer("pids", torch.arange(c.max_position_embeddings).unsqueeze(0))

    def forward(self, ids, wh=None):
        x = self.word(ids) + self.pos(self.pids[:, :ids.size(1)])
        if wh is not None:
            x = x + self.wh(wh)
        return self.drop(x)

# ── Model ──
class Core(PreTrainedModel):
    config_class = HumGPTConfig
    def __init__(self, c):
        super().__init__(c)
        self.embed = Embed(c)
        self.dec = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(c.hidden_size, c.num_attention_heads,
                                       c.intermediate_size, c.dropout, batch_first=True),
            num_layers=c.num_hidden_layers)
        sz = c.max_position_embeddings
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(sz))

    def forward(self, ids, wh=None):
        h = self.embed(ids, wh)
        m = self.mask[:h.size(1), :h.size(1)]
        return BaseModelOutputWithPast(last_hidden_state=self.dec(h, h, tgt_mask=m))

class LM(PreTrainedModel):
    config_class = HumGPTConfig
    _tied_weights_keys = {}
    def __init__(self, c):
        super().__init__(c)
        self.model = Core(c)
        self.head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)

    def forward(self, input_ids, wh_tag_ids=None, labels=None, **kw):
        h = self.model(input_ids, wh_tag_ids).last_hidden_state
        logits = self.head(h)
        loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1)) if labels is not None else None
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits)

    def generate(self, ids, max_new=5, temp=0.7):
        self.eval()
        with torch.no_grad():
            for _ in range(max_new):
                h = self.model(ids).last_hidden_state
                nxt = torch.multinomial(torch.softmax(self.head(h[:, -1:]) / temp, dim=-1).squeeze(1), 1)
                ids = torch.cat([ids, nxt], dim=1)
        return ids

# ── Run ──
print(f"GPU: {torch.cuda.get_device_name(0)}")
dev = torch.device("cuda")
model = LM(config).to(dev)
n = sum(p.numel() for p in model.parameters())
print(f"Params: {n:,}  ({n*4/1024**2:.1f} MiB)")

torch.cuda.synchronize()
t0 = time.time()

# one step: "hi" with 6W1H axis tags (WHAT=0, HOW=5)
ids = torch.tensor([[10, 20]], device=dev)
wh  = torch.tensor([[0, 5]],  device=dev)
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=6e-4)
out = model(input_ids=ids, wh_tag_ids=wh, labels=ids)
out.loss.backward()
opt.step()

torch.cuda.synchronize()
ms = (time.time() - t0) * 1000
print(f"Loss: {out.loss.item():.4f}  Step: {ms:.0f}ms  tok/s: {2/(ms/1000):.0f}")

# generate
p = torch.tensor([[10]], device=dev)
g = model.generate(p)
print(f"Generate: 1 → {g.shape[1]} tokens  PASS")
