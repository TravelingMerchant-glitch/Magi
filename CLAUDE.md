# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install (poetry is blocked — use pip editable)
pip install -e .

# Verify the full pipeline (28 assertions, ~7 seconds)
PYTHONPATH=src python -m magi.scripts.smoke_test

# Tag QA datasets with 6W1H axis labels
PYTHONPATH=src python src/magi/scripts/tag_qa_datasets.py

# Train base V3 model through L0→L3 curriculum
PYTHONPATH=src python src/magi/scripts/train_base_v3.py

# Resume from a checkpoint
PYTHONPATH=src python src/magi/scripts/train_base_v3.py --resume output/checkpoints/v3_L1

# Quick training smoke test (200 steps, ~4 min)
PYTHONPATH=src python src/magi/scripts/train_base_v3.py --steps 50

# Colab GPU smoke test (self-contained, no deps beyond torch+transformers)
colab run --gpu T4 tests/magi_smoke.py

# Verify a checkpoint
PYTHONPATH=src python src/magi/scripts/verify_checkpoint.py output/checkpoints/v3_base_final

# Lint (Ruff)
ruff check src/

# Format (Ruff)
ruff format src/

# Type check (when mypy installed)
mypy src/magi/
```

Always run scripts with `PYTHONPATH=src` — the `magi` package is under `src/`. The `pip install -e .` uses poetry-core in the build backend but may fail in headless environments; `PYTHONPATH=src` always works.

## Architecture

MAGI is a biologically-inspired Transformer (`HumGPTForCausalLM`) that maps the 6W1H interrogative framework (What/Where/When/Why/Who/How/Which) onto Transformer operations. It is a **dual-system architecture**: a fast hippocampal indexer (6W1H tagging → gated selection) paired with a slow cortical generator (8-compartment MoE → fusion → output).

### 6W1H → Transformer mapping
- **What/Who → Q** (Query): what entity, who is the agent
- **Where/Which → K** (Key): spatial location, selection among alternatives
- **When/Why → V** (Value): temporal context, causal explanation
- **How → Attention & Output**: procedural transformation, execution
- **Recursive → Residual stream**: self-reference feedback

### L1/L2 hierarchical gating
L1 axes (WHAT, WHERE, WHEN) are unconditional — they ground the model in basic reality. L2 axes (WHY, WHO, HOW, WHICH) are **gated by L1 confidence** via sigmoid: a token only gets WHY routing if the model is confident about WHAT and WHEN. This is the mechanism behind the curriculum and the 530× learning acceleration (V2 vs V1).

### Compartment pipeline (in `HumGPTModel.forward()`)
The 8 compartments are full `nn.Module` sub-networks, not interchangeable FFN experts:

1. **Brainstem** (L0) — positional + epoch encoding, temperature, circadian phase → `[B,T,H]`
2. **Occipital** (L0) — token embedding projection, WHAT/WHO → Q. Shares `word_embeddings` with main model.
3. **Parietal** (L1) — cross-attention to frozen taxonomy nodes, WHERE → K
4. **Temporal** (L2) — episodic pattern store/retrieve via cosine similarity, WHEN → V
5. **Limbic** (L3) — valence/arousal/urgency projection, WHY modulation
6. **Frontal** (L4) — connectome-gated cross-compartment attention, HOW (plan)
7. **Cerebellar** (L4) — refinement MLP, fast balance correction, HOW (refine)
8. **Thalamus** — priority computation over all active compartments, gates fusion
9. **MotorBus** — priority-weighted compartment fusion, limbic urgency modulation, DPM output

Compartments are **curriculum-gated** via `ExpertRegistry` and `CURRICULUM_COMPARTMENTS` in `magi.types`. At L0, only Brainstem/Occipital/Thalamus are active. Each level unlocks more.

### MoE routing (3-level, in `magi.model.moe.router`)
1. **Tag-conditioned**: 6W1H axis → which compartments are relevant (e.g., WHAT→Occipital, WHERE→Parietal)
2. **Connectome**: learned linear projection `gate_proj(hidden_states)` produces real-valued logits
3. **Trust**: G/Y/R gate states (GREEN≥0.70, RED<0.40) multiplicatively scale router weights

The aux loss (Mixtral formula: `N * sum(f_i * P_i)`) plus router z-loss is added to the CE loss in `HumGPTForCausalLM.forward()`.

### Trust gating (G/Y/R)
- **GREEN** (conf ≥ 0.70, ptsd < 0.30): full weight, gradients flow, G-lock propagation
- **YELLOW** (else): reduced weight (0.5×), requires additional grounding
- **RED** (conf < 0.40 or ptsd ≥ 0.50): blocked, zero gradient

Trust follows: `W_a(t+1) = λ·W_a(t) + α·(1 - S)` where S is surprise. Trust inheritance: new compartments unlocked at higher curriculum levels receive R/Y/G signals from already-trained L0 compartments.

### Curriculum (L0→L5)
Defined in `magi.types.CurriculumLevel` and `CURRICULUM_COMPARTMENTS`:
- L0 Sensorimotor (WHAT): Brainstem, Occipital, Thalamus
- L1 Spatial (WHERE/WHICH): +Parietal
- L2 Episodic (WHEN): +Temporal
- L3 Causal (WHY): +Limbic
- L4 Procedural (HOW): +Frontal, +Cerebellar
- L5 Self-Modelling (WHO): +MotorBus (full connectivity)

### Key types (`src/magi/types.py`)
`CompartmentID`, `AxisID`, `GateColor`, `CurriculumLevel`, `SignalType`, `CycleState`, `DPMMode`. Also: `L1_AXES`, `L2_AXES`, `L2_DEPENDENCIES`, `CURRICULUM_COMPARTMENTS` — these maps are the single source of truth for routing logic.

### Path resolution (`src/magi/config/__init__.py`)
All paths resolve from `_REPO_ROOT` which auto-detects from the config file location (two levels up from `src/magi/`). Override with `MAGI_HOME`. Key paths: `DATA_DIR`, `TAXONOMY_DIR`, `OUTPUT_DIR`, `CHECKPOINT_DIR`, `LOG_DIR`. All output dirs are auto-created on import.

## Model and Training

### Config presets (`src/magi/config/configuration.py`)
`config_tiny()`: vocab=4096, hidden=256, layers=4, heads=8 → ~9.9M params. `config_small()`: vocab=8192, hidden=512, layers=8 → ~50M. `config_base()`: vocab=32000, hidden=768, layers=12 → ~150M.

### Tokenizer (`src/magi/tokenization/interrogative_tokenizer.py`)
Rule-based spaCy POS/NER → 6W1H axis tags. Word-level (not BPE). 4096 vocab default. Returns `InterrogativeEncoding` with `input_ids`, `axis_ids`, `axis_names`, `confidence_mask`. Causal keywords (because, therefore, reason) trigger WHY axis. OOV words map to UNK (3), not wrap-around.

**For inference/generation:** axis_ids are just integers 0-6 — no spaCy needed. The model defaults to all-WHAT (axis=0) when none are provided. Only training data tagging requires spaCy.

### Training data
13 QA datasets in `staging/import/raw/datasets/` (~103M tokens). `tag_qa_datasets.py` converts them to 6W1H-tagged JSONL at `data/6w1h_train.jsonl`. `SixW1HDataset` in `train_base_v3.py` loads this for training.

### Checkpoints
Saved via standard HF `save_pretrained()` → `config.json` + `model.safetensors` (~74MB for tiny). Must be saved/loaded from `HumGPTForCausalLM` (not bare `HumGPTModel`) to avoid `model.*` prefix mismatch. Each checkpoint directory should have a `model_card.json` with full audit trail.

## Constraints and Known Issues

- **CPU-only**: No GPU available. Training at ~100-120 tok/s on 9.9M params. `unsloth` import crashes without GPU — use `try/except` guard.
- **Poetry blocked**: DBus/secretstorage dependency prevents poetry usage. Use `pip install -e .` and `PYTHONPATH=src`.
- **_init_weights overwrites loaded weights**: `from_pretrained()` loads weights correctly, then `_init_weights` is called during `post_init()` which re-initializes some weights. Loaded model has correct parameter count but different values than saved model. Forward pass still works. This is tracked as the C1 residual issue.
- **Word-level tokenizer**: No subword/BPE. Vocabulary limited to unique words seen during tokenizer lifetime. For generation, unseen words become UNK. BPE migration is planned for Phase 5d.
- **WHY axis coverage**: Rule-based POS/NER tagging produces ~0% WHY tags. Causal keyword detection helps but coverage remains low. Best addressed via trained classifier or taxonomy-grounded axis vectors (Phase 5d).
- **Transformer version**: v5.5.0 requires `_tied_weights_keys` as a dict (not list). Using list form crashes `save_pretrained()`.
- **Model config vs tokenizer vocab**: Both must use the same `vocab_size` (currently 4096 for tiny). Mismatch causes index out of bounds.
- **All scripts use `Path(__file__).resolve().parent.parent.parent`** to find the project root — this resolves to `src/magi/scripts/..`/`..`/`..` = repo root (3 hops).

## Documentation Map

Active specs are authoritative for implementation. Key docs: `docs/blueprint.md` (architecture), `docs/ADR.md` (decisions), `docs/curriculum.md` (training stages), `docs/6w1h_trust_engine.md` (trust gating), `docs/differential_mode.md` (predictive coding), `docs/cognitive_signal_bus.md` (40 Hz cycle).

Progress tracking: `TODO.md` (task list), `docs/PROJECT.md` (goals + milestones), `docs/proglog.md` (permanent log), `docs/RESOURCE_MAP.md` (cross-reference), `docs/MODULE_LEGEND.md` (key codes).

Spec docs in `docs/specs/` are Phase X outputs — future implementation targets, not current code.
