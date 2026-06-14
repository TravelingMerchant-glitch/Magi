# HUM-GPT: Hippocampal Unified Memory for Generative Pre-trained Transformers

**Authors:** [Team]  
**Keywords:** hippocampal memory, compositional binding, generative replay, schema consolidation, RAG replacement, curriculum learning, 6W1H interrogative framework

## Abstract

Large language models augmented with retrieval (RAG) treat long-term memory as a static, non-compositional look-up. In contrast, biological memory — particularly the hippocampal-cortical system — constructs knowledge by binding reusable primitives into episodes and actively consolidating them into generative schemas. This gap limits the ability of current agents to perform zero-shot compositional inference, to benefit from accelerated curricula, and to integrate new knowledge without forgetting.

We propose **HUM-GPT**, a dual-system architecture that pairs a fast hippocampal-like episodic indexer with a slow Transformer-based generative model. The hippocampal module binds experiences as sparse, structured triples and gates encoding via prediction error. During offline "sleep" phases, it replays episodic traces to train the cortical model to reconstruct missing details and extract abstractions. At inference, the system performs schema-guided constructive recall rather than exact retrieval.

The architecture is further grounded by the **6W1H interrogative framework**, which maps the primitive axes of human inquiry (What/Who, Where/Which, When/Why, How) directly onto Transformer tensor operations (Q, K, V, Attention) and the residual stream. This provides a canonical decomposition of the 40 Hz inference cycle into interrogative-driven states.

We argue this design addresses four key mismatches with biology — compositionality, consolidation, generative reconstruction, and lifelong learning — while providing a programmable substrate for exponentially accelerated curricula. We outline the architecture's components, discuss anticipated advantages (zero-shot recombination, reduced forgetting, curriculum compression) and candidly assess open challenges, including increased complexity, the need for explicit sleep scheduling, and the current immaturity of evaluation benchmarks for constructive memory.

HUM-GPT is presented as a concrete computational hypothesis for bridging the gap between Transformer-based agents and the memory systems that enable rapid, flexible learning in nature.

## Architecture Overview

```
                    ┌─────────────────────────────────────────┐
                    │         TrustGatedAxiomaticEngine        │
                    │  (per-token trust accumulation via       │
                    │   dual-pass D/P/M assertions)            │
                    └──────────────┬──────────────────────────┘
                                   │ governs every token
    ┌──────────────────────────────┼──────────────────────────────┐
    │                              │                              │
    ▼                              ▼                              ▼
┌─────────┐              ┌─────────────────┐            ┌─────────────────┐
│ Tokenizer│              │  Deterministic   │            │  HUM-GPT Model  │
│ 6W1H tag│──────────────▶│  StateEngine     │───────────▶│  8-Compartment  │
│ per tok │              │  X→Y→Z→§→X'     │            │  MoE + Replay   │
└─────────┘              └─────────────────┘            └─────────────────┘
                                   │                              │
                                   ▼                              ▼
                          ┌─────────────────┐            ┌─────────────────┐
                          │  Trust Vector    │            │  Cognitive Bus  │
                          │  G/Y/R per axis  │───────────▶│  40 Hz Cycle    │
                          │  accumulated W   │            │  Coaching Signal│
                          └─────────────────┘            └─────────────────┘
```

## Data Flow

1. `InterrogativeTokenizer` tags each token with 6W1H role + initial confidence
2. `TrustGatedAxiomaticEngine` runs dual-pass (forward D→P→M, inverse M→P→D) per axis (X/Y/Z/i), accumulating trust weights via `W = λW + α(F_score × I_score)`
3. `DeterministicStateEngine` executes the state transformation `X(n) = X(n−1) + §` with residual feedback
4. Trust status (G/Y/R) gates whether the token proceeds through the compartment router
5. `CognitiveSignalBus` orchestrates the 40 Hz cycle; coaching signals emitted on YELLOW/RED

## Key Innovations

1. **Compositional Binding:** ParietalExpert magnitude nodes + TemporalExpert episodic store encode (subject, relation, object) triples with distance-aware similarity
2. **Replay-Based Consolidation:** REM-like replay for creative association, NREM-like replay for schema extraction — both at silicon speed
3. **Interrogative-Gated MoE:** 8 brain-compartment experts routed by 6W1H tag conditioning with learned top-k gating
4. **Trust-Gated Forward Pass:** Dual-pass D/P/M assertions produce per-token G/Y/R signals that gate compartment access
5. **Live Weight Compaction:** Importance-based pruning during training with safety rollback — implementing biological synaptic pruning
6. **Differential Predictive Coding:** Prior belief vs. current observation surprise tracking per compartment

## Advantages

- Zero-shot compositional understanding of novel primitive combinations
- Exponentially accelerated curriculum (25 biological years → hours of compute)
- Reduced catastrophic forgetting via sleep-phase consolidation
- Full audit trail via structured journal capture (every event, coaching signal, compaction logged)
- Constructive recall fills schematic gaps rather than retrieving exact matches

## Open Challenges

- Dual-phase (wake/sleep) training loop increases orchestration complexity
- Schema extraction stability during early consolidation phases
- Evaluation benchmarks for "constructive recall" are immature
- Scaling 8-compartment MoE to production model sizes requires careful engineering
- Cold-start: initial primitive binding requires curated data or synthetic environments

## Integration with Existing Work

The predecessor `human_cognitive_template.py` in `src/000/magi/` implements the 8-compartment MoE with G/Y/R coaching and developmental gestation. HUM-GPT extends this with:
- 6W1H interrogative tokenization and routing
- Dual-pass trust accumulation
- Explicit sleep/wake replay consolidation
- Structured package design (separation of config, model, memory, curriculum, signal_bus)
