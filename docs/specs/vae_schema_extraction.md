# C7: VAE Schema Extraction During NREM Replay

**Priority:** HIGH
**Source claim:** `docs/abstract.md`, `docs/curriculum.md` — "NREM-like replay extracts schemas via a VAE-like or predictive-coding loss"
**Implementation:** `src/magi/memory/schema_extractor.py` (placeholder VAE exists)

---

## 1. What This Is

During NREM sleep phases, the replay buffer feeds past episodes through a variational
autoencoder (VAE). The VAE compresses hidden state representations into a latent schema
space, then reconstructs them. The reconstruction loss + KL divergence regularizes the
latent space, encouraging it to capture the **invariant structure** across similar episodes.

Schemas are the latent representations — they encode "what these episodes have in common"
abstracted away from specific token sequences.

---

## 2. Architecture

```
ReplayBuffer (NREM sample)
    │
    ▼
hidden_states [B, H]  ──► Encoder ──► mu [B, L], logvar [B, L]
                                         │
                                    reparameterize
                                         │
                                         ▼
                                       z [B, L]
                                         │
                                         ▼
                                     Decoder ──► reconstructed [B, H]
```

### 2.1 Encoder
- Input: [B, H] hidden states from replay buffer
- Two linear layers with GELU
- Output: mu [B, L] and logvar [B, L] where L = latent_dim (default 64)

### 2.2 Latent Space
- Dimensionality: L = 64 (configurable)
- Regularized by KL divergence: `KL = -0.5 * sum(1 + logvar - mu² - exp(logvar))`
- Beta-VAE formulation with β weighting for disentanglement

### 2.3 Decoder
- Input: z [B, L] sampled from N(mu, exp(logvar/2))
- Two linear layers with GELU
- Output: reconstructed [B, H]

---

## 3. Loss Function

```
L_total = L_recon + β * L_KL

L_recon = MSE(reconstructed, original_hidden)
L_KL    = -0.5 * Σ(1 + logvar - μ² - exp(logvar))
```

β controls the trade-off between reconstruction fidelity and latent regularization.
Default β = 1.0. Higher β → more disentangled latents, lower reconstruction quality.

---

## 4. Integration Points

### 4.1 With SleepScheduler
- NREM phases trigger schema extraction
- `sleep_scheduler.get_replay_type(step)` returns "NREM_like" for steps after REM threshold
- During NREM, `schema_extractor.forward()` is called on replay batches

### 4.2 With EpisodicStore
- Extracted schemas (latent mu vectors) are stored alongside episodic patterns
- Schema prototypes serve as "summary keys" for faster retrieval
- `episodic_store.schema_keys` could store cluster centroids

### 4.3 With ConsolidationLoop
- `consolidation_loop.extract_schema()` currently returns mean hidden state
- Replace with VAE forward pass: encode → mean mu → this is the schema
- Store schema in episodic store for future retrieval

### 4.4 With Curriculum Advancement
- Schema extraction quality could serve as an advancement metric
- When schemas stabilize (low KL divergence variance), advance curriculum level
- This ensures the model has "understood" the current level before advancing

---

## 5. Current Implementation

`src/magi/memory/schema_extractor.py` has a minimal Beta-VAE placeholder:
- Encoder: Linear(256→256), GELU, Linear(256→128)  [mu + logvar, 64 each]
- Decoder: Linear(64→256), GELU, Linear(256→256)
- `vae_loss()` computes recon_loss + beta * kl_loss
- `extract_schema()` returns mean mu vector

Verified forward pass: recon [4,256], VAE loss 9.23 (with random init).

---

## 6. Open Questions

1. **Optimal latent dimension?** Start with L=64. May need tuning based on hidden_dim.
2. **Beta scheduling?** Start β=1.0, anneal to higher values as training progresses?
3. **Schema storage format?** Mean mu vector? Cluster centroid? Full distribution parameters?
4. **How many schemas per curriculum level?** One per domain? One per axis? Learned via clustering?
5. **Schema retrieval during wake?** Should the model attend to stored schemas during forward pass?
6. **Training the VAE?** Joint with model? Separate optimizer? Alternating wake/sleep phases?
