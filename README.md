# Magi — HUM-GPT × 6W1H

**Hippocampal Unified Memory for Generative Pre-trained Transformers**

A biologically-inspired, interrogative-grounded Transformer architecture that pairs a fast hippocampal episodic indexer with a slow cortical generative model, organized around the 6W1H (What, Where, When, Why, Who, How, Which) interrogative framework.

```
                    ┌─────────────────────────────┐
                    │     InterrogativeTokenizer   │
                    │   tags tokens by 6W1H axis   │
                    └──────────────┬──────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
              ▼                    ▼                    ▼
    ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
    │  Brainstem      │  │  Occipital      │  │  Thalamic       │
    │  pos/epoch/temp │  │  WHAT/WHO → Q   │  │  Relay → gate   │
    └────────┬────────┘  └────────┬────────┘  └────────┬────────┘
             │                    │                    │
             └────────────────────┼────────────────────┘
                                  │
       ┌──────────────────────────┼──────────────────────────┐
       │                          │                          │
       ▼                          ▼                          ▼
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│  Parietal        │   │  Temporal        │   │  Limbic          │
│  WHERE/WHICH→K   │   │  WHEN → V        │   │  WHY → VAU       │
│  spatial bind    │   │  episodic index  │   │  emotion mod     │
└────────┬─────────┘   └────────┬─────────┘   └────────┬─────────┘
         │                      │                      │
         └──────────────────────┼──────────────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              │                 │                 │
              ▼                 ▼                 ▼
    ┌─────────────────┐  ┌─────────────┐  ┌─────────────────┐
    │  Frontal        │  │  Cerebellar │  │  Motor Bus      │
    │  HOW→plan       │  │  refine     │  │  fuse + emit    │
    │  connectome attn│  │  fast loop  │  │  DPM output     │
    └─────────────────┘  └─────────────┘  └─────────────────┘
```

## Why 6W1H?

The 6W1H architecture is a **training accelerator**. Every token carries an axis tag
(WHAT/WHERE/WHEN/WHY/WHO/HOW/WHICH) and a G/Y/R gate state. This means:

1. **Free supervision** — axis tags tell the model what kind of information each token carries before processing it.
2. **No wasted compute** — RED-gated tokens produce zero gradient. The model doesn't learn from data it can't yet understand.
3. **Automatic curriculum** — L2 reasoning (WHY/HOW) is structurally blocked until L1 grounding (WHAT/WHERE/WHEN) is confident.
4. **Auditable** — every activation carries a 6W1H trail: what entity, where in the taxonomy, when it fired, why it was attributed, how it transformed.

**Expected efficiency:** A 6.76M-param MAGI model can complete a full L0→L5 curriculum
in ~1.1 hours on CPU (~1.3M tokens, 331 tok/s). With curriculum staging alone, this
is a **~400× reduction** vs naive monolithic training. With Unsloth LoRA + GGUF quantization,
targeting **~1,200× total speedup**.

**Comparison point:** Karpathy's llm.c GPT-2 (124M) takes 90 min on 8×A100 GPUs
for 10B tokens (~$20). MAGI targets comparable results at 1/1000th the compute
by training on the right data at the right time, not all data at once.

## Quickstart

```bash
# Install
git clone <repo-url> magi
cd magi
pip install -e .

# Verify the pipeline (28 checks, ~7 seconds)
PYTHONPATH=src python -m magi.scripts.smoke_test

# Tag QA datasets with 6W1H labels
PYTHONPATH=src python src/magi/scripts/tag_qa_datasets.py

# Train a base model (smoke test: 200 steps, ~4 minutes)
PYTHONPATH=src python src/magi/scripts/train_base_v3.py --steps 50

# Full L0→L3 curriculum training (5000 steps, ~2-6h CPU)
PYTHONPATH=src python src/magi/scripts/train_base_v3.py

# Verify a checkpoint
PYTHONPATH=src python src/magi/scripts/verify_checkpoint.py output/checkpoints/v3_base_final
```

## Development

Quick wins for exploring the codebase — each is self-contained and demonstrates a different subsystem.

### Quick Wins

| # | Task | Time | What It Exercises | Key Files | TODO Ref |
|---|------|------|-------------------|-----------|----------|
| 1 | **Smoke test** | 10s | Full pipeline: model→tokenizer→forward→backward→save→load→generate | `scripts/smoke_test.py` | 5.7 |
| 2 | **First checkpoint** | 4 min | Curriculum staging, compartment unlocking, MoE routing, model cards | `scripts/train_base_v3.py --steps 50` | 5.6 |
| 3 | **Verify a checkpoint** | 2 min | Save/load round-trip, loss continuity, forward integrity, generation sanity | `scripts/verify_checkpoint.py` | 5.7 |
| 4 | **First GGUF** | ~1h | HF→GGUF conversion, quantization, size/speed measurement | `training/utils/gguf/convert_hf_to_gguf.py`, `training/utils/gguf/safe_convert_hf_to_gguf.py` | 5c.3 |
| 5 | **Basic inference** | 30 min | Load checkpoint, run `model.generate()`, inspect gate states and compartment activation | `model/modeling_hum_gpt.py` (`HumGPTForCausalLM.generate()`) | 5e.1 |
| 6 | **LoRA fine-tune** | ~2h | Fine-tune a base model on a specific QA domain, compare compartment patterns before/after | `training/utils/gguf/train_with_unsloth.py` (CPU fallback via `training_engine.py`) | 5e.2 |
| 7 | **Tokenize custom data** | 30 min | Run `InterrogativeTokenizer` on your own text, inspect axis distribution and confidence | `tokenization/interrogative_tokenizer.py` | — |
| 8 | **TinyStories run** | ~4h | Train L0→L3 on narrative data for semi-coherent story generation, compare vs dense baseline | `scripts/train_base_v3.py` (point `--data` at TinyStories JSONL) | 5d.2 |
| 9 | **Multi-turn experiment** | ~3h | Train with conversation format (`<|user|>...<|assistant|>...`), track 6W1H attribution across turns | `scripts/train_base_v3.py` (adapt `SixW1HDataset`) | 5d.3 |
| 10 | **Compartment ablation** | ~2h | Train with one compartment disabled, compare loss curves and gate distributions | `model/modeling_hum_gpt.py` (`_active_compartments`), `scripts/train_base_v3.py` | — |

### Quick Wins in Detail

#### 1. First GGUF Conversion (TODO 5c.3)

Convert a trained V3 checkpoint to GGUF format for quantized inference.

```bash
# After training a base model:
PYTHONPATH=src python -c "
from magi.training.utils.gguf.convert_hf_to_gguf import convert
# Requires registering HumGPT model type in the converter's _model_classes registry
# See safe_convert_hf_to_gguf.py for the wrapper pattern
"
```

**What to check:** File size reduction (74MB safetensors → ? MB GGUF), inference speed delta, quantization accuracy at 4-bit/8-bit.

**Related:** `training/utils/gguf/export_base_to_gguf.py` has a morph-omega reference implementation. The `convert_hf_to_gguf.py` is a generic llama.cpp converter supporting 50+ architectures — a HumGPT `Model` subclass needs to be registered with the tensor name mapping.

#### 2. Basic Inference Test (TODO 5e.1)

Load a checkpoint and run inference, inspecting the model's internal state.

```python
from magi.config.configuration import config_tiny
from magi.model.modeling_hum_gpt import HumGPTForCausalLM

model = HumGPTForCausalLM.from_pretrained("output/checkpoints/v3_base_final")
model.eval()

# Generate
out = model.generate(torch.randint(0, 4096, (1, 8)), max_new_tokens=20, temperature=0.7)

# Inspect internal state
print(f"Active compartments: {[c.name for c in model.model._active_compartments]}")
print(f"Gate snapshot: {model.model._last_gate_snapshot}")
print(f"MoE aux loss: {model.model._last_aux_loss:.4f}")
print(f"Router z-loss: {model.model._last_router_z_loss:.4f}")
```

**What to check:** No NaN values, gate distribution is sane (mostly GREEN/YELLOW), compartments activate in expected order, generation produces valid token IDs.

#### 3. TinyStories Narrative Training (TODO 5d.2)

Train on TinyStories (synthetic children's stories, ~3M records) for first semi-coherent narrative output.

```bash
# First, convert TinyStories to 6W1H-tagged format:
PYTHONPATH=src python -c "
from datasets import load_dataset
from magi.tokenization.interrogative_tokenizer import InterrogativeTokenizer
import json

ds = load_dataset('roneneldan/TinyStories', split='train')
tokenizer = InterrogativeTokenizer(vocab_size=4096)

with open('data/tinystories_6w1h.jsonl', 'w') as f:
    for i, example in enumerate(ds):
        if i >= 50000: break  # 50K stories for CPU training
        text = example['text']
        enc = tokenizer.encode_interrogative(text, max_length=256, truncation=True)
        f.write(json.dumps(enc.to_dict()) + '\n')
"

# Train with narrative data
PYTHONPATH=src python src/magi/scripts/train_base_v3.py --data data/tinystories_6w1h.jsonl
```

**What to check:** Loss convergence on narrative text (expect slower than QA data), generation produces story-like sequences (subject-verb-object structure), L3 Limbic compartment shows WHY-tagged activation on causal phrases. Compare against a same-size dense GPT-2 baseline trained on the same data.

#### 4. Multi-turn Conversation (TODO 5d.3)

Format training data with conversation markers and track 6W1H attribution across turns.

```python
# Conversation format for SixW1HDataset:
# "<|user|> What causes rain? <|assistant|> Rain is caused by condensation of water vapor in clouds. <|user|> Why does it only rain sometimes? <|assistant|> ..."

# The InterrogativeTokenizer will tag:
#   "What" → WHAT (WH-word), "causes" → WHY (causal keyword)
#   "rain" → WHAT (noun), "condensation" → WHAT (noun)
#   "Why" → WHY (WH-word)
```

**What to check:** Model learns turn-taking structure, WHY-tagged tokens route to Limbic compartment, trust inheritance across turns (confidence from turn 1 carries to turn 2).

### Active TODO Phases

| Phase | Status | Key Deliverable | Primary Files |
|-------|--------|-----------------|---------------|
| **5a** First Model | `in_progress` | Checkpoint pipeline built, full run pending | `scripts/train_base_v3.py`, `scripts/verify_checkpoint.py` |
| **5b** Compartment Automation | `planned` | ExpertRegistry wiring, per-compartment loss, trust inheritance | `model/moe/expert_registry.py`, `specs/per_compartment_training.md` |
| **5c** Fixes & Conversion | `in_progress` | C1✅ save/load, C2 Unsloth guard, C3 GGUF test | `training/utils/gguf/`, `model/modeling_hum_gpt.py` |
| **5d** Generalist Training | `planned` | TinyStories, CoT, multi-turn conversation | `scripts/train_base_v3.py`, `specs/post_curriculum_training.md` |
| **5e** Inference & Fine-tuning | `planned` | GGUF inference, LoRA experiments, quantized benchmarks | `training/utils/gguf/`, `scripts/verify_checkpoint.py` |
| **C5** Unit Tests | `planned` | test_gating.py, test_compartments.py, test_model.py | `tests/` |
| **U** CLI/REPL | `deferred` | `:think`, `:trail`, `:gate`, `:level` REPL commands | `legacy_dictgen_system.md`, `signal_bus/` |

### Key Systems Reference

| Concept | Implementation | Spec Doc |
|---------|---------------|----------|
| 6W1H → Q/K/V mapping | `model/attention/interrogative_attention.py` | `blueprint.md` |
| G/Y/R trust gating | `gating/ryg_gate.py`, `gating/gate_logic.py` | `6w1h_trust_engine.md` |
| L1/L2 hierarchical gate | `gating/l1_l2_gating.py`, `gating/sixw1h_router.py` | `6w1h_trust_engine.md` |
| Compartment MoE routing | `model/moe/router.py` (3-level: tag→connectome→trust) | `moe_compatibility.md` |
| Curriculum staging | `model/moe/expert_registry.py`, `types.py` (`CURRICULUM_COMPARTMENTS`) | `curriculum.md` |
| 40 Hz inference cycle | `signal_bus/cognitive_signal_bus.py`, `signal_bus/cycle_state.py` | `cognitive_signal_bus.md` |
| Differential predictive coding | `differential/prior_store.py`, `differential/surprise.py`, `differential/trust_updater.py` | `differential_mode.md` |
| Sleep/wake replay | `memory/replay_buffer.py`, `memory/consolidation.py`, `memory/sleep_scheduler.py` | `curriculum.md` |
| Episodic memory store | `memory/episodic_store.py` (trust-tagged cosine retrieval) | `curriculum.md` |
| Coaching signals | `signal_bus/coaching.py` (CoachInjector, 9-state matrix) | `forekit_investigation.md` |
| Activation trail audit | `docs/activation_trail.md` (spec), `model/modeling_hum_gpt.py` (`_last_gate_snapshot`) | `activation_trail.md` |
| Runtime logging | `utils/runtime_logger.py` (RuntimeStats, auto-flush) | — |
| Model cards | `model_card.json` alongside `config.json` in checkpoint dirs | — |

## Architecture

HUM-GPT is a **dual-system architecture**:

| System | Role | Implementation |
|--------|------|----------------|
| **Hippocampal Indexer** (fast) | Episodic one-shot pattern binding | 6W1H token tagging → L1/L2 gated candidate selection → taxonomy cross-attention |
| **Cortical Generator** (slow) | Schema consolidation, generative output | 8 brain-compartment MoE → connectome-gated fusion → DPM-gated output head |

**Key innovations:**
- **6W1H → Transformer mapping**: What/Who→Q, Where/Which→K, When/Why→V, How→Attention & Output
- **L1/L2 hierarchical gating**: L1 axes (WHAT, WHERE, WHEN) are unconditional; L2 axes (WHY, WHO, HOW, WHICH) are gated by L1 confidence via sigmoid
- **Taxonomy as hard prior**: 435 frozen taxonomy nodes with pre-computed HD vectors (D=10000), injected as attention bias (not learned)
- **G/Y/R trust gating**: Dual-pass 3-axis assertions (Deterministic, Probabilistic, Morphological) with weight accumulation
- **8 brain compartments**: Each `nn.Module` with specialized architecture — not interchangeable FFN experts

## Variants

Magi ships with three preserved standalone variants for experimentation and ablation:

| Variant | Module | Params | Use Case |
|---------|--------|--------|----------|
| **Dense Taxonomy-Gated** | `magi.variants.taxonomy_gpt` | ~18M | Domain-constrained QA, hard taxonomy constraints |
| **Brain-Compartment MoE** | `magi.variants.brain_moe` | ~25M | Compartment ablation, connectome analysis |
| **Cognitive Signal Bus** | `magi.variants.cognitive_bus` | N/A | System integration testing, coaching verification |

```python
from magi.variants import get_variant, list_variants

# List all available variants
for v in list_variants():
    print(f"{v.name}: {v.description} ({v.lineage})")

# Get a specific variant
model = get_variant("brain_moe", config={"num_layers": 4, "hidden_size": 256})
```

## Documentation

See **[docs/index.md](docs/index.md)** for the full documentation map.

### Key References

| Document | What It Answers |
|----------|----------------|
| [docs/abstract.md](docs/abstract.md) | What are we building? |
| [docs/ADR.md](docs/ADR.md) | Why this design? |
| [docs/blueprint.md](docs/blueprint.md) | How is the package structured? |
| [docs/curriculum.md](docs/curriculum.md) | How does training progress? |
| [docs/6w1h_trust_engine.md](docs/6w1h_trust_engine.md) | How does the trust engine work? |
| [docs/MODULE_LEGEND.md](docs/MODULE_LEGEND.md) | What do all the codes/keys mean? |
| [docs/RESOURCE_MAP.md](docs/RESOURCE_MAP.md) | Where is everything? |
| [docs/development_pipeline.md](docs/development_pipeline.md) | What's the plan and milestones? |
| [docs/gap_analysis.md](docs/gap_analysis.md) | What's done vs missing? |
| [docs/activation_trail.md](docs/activation_trail.md) | How is activation provenance traced? |

### 6W1H Framework

The architecture is grounded in the **[ASTE 4-tier pipeline](docs/6w1hDocuments/6w1h%20Represent.txt)**:
```
Constant:0 (What/Who → Q) → Argument:1 (Where/Which → K) → Potential:n (When/Why → V) → Transformation:i (How → Attention/Output)
```

## Citation

```bibtex
@software{magi_hum_gpt,
  title        = {Magi: HUM-GPT × 6W1H — Hippocampal Unified Memory Transformer},
  year         = {2026},
  url          = {<repo-url>}
}
```

## License

[to be determined]

---

*Magi is experimental research software. APIs and architectures are in active development.*
