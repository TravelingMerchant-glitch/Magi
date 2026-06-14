# Architecture Decision Record: Biologically-Inspired Memory for Transformer Systems (HUM-GPT)

**Status:** Proposed  
**Date:** 2026-05-23  
**Deciders:** [Team]  
**Supersedes:** Standard RAG + Transformer baseline

## Context

Modern language agents rely on retrieval-augmented generation (RAG) over flat vector stores to simulate long-term memory. However, this approach deviates fundamentally from the hippocampal-cortical memory architecture observed in mammals. The "Attention Is All You Need" family treats context as a sequential buffer, lacking the compositionality, generative reconstruction, and multi-timescale consolidation that enable biological systems to exhibit accelerated curriculum learning, zero-shot inference in novel situations, and lifelong integration without catastrophic forgetting.

## Problem Statement

Biological memory (as evidenced by connectome and developmental neuroscience) differs from current Transformer + RAG pipelines in four critical ways:

1. **Compositional Binding vs. Flat Retrieval**
   The hippocampus binds reusable primitives (space, objects, rewards) into compositional episodes. RAG retrieves flat chunks, unable to recombine them for novel queries.

2. **Active Consolidation vs. Static Lookup**
   Offline hippocampal replay trains cortical generative models, abstracting schemas. RAG performs exact nearest-neighbor retrieval with no latent restructuring.

3. **Generative Reconstruction vs. Exact Match**
   Recall is a constructive, schema-guided process that fills gaps. RAG cannot infer missing context — it only retrieves stored fragments.

4. **Lifelong Integration vs. Catastrophic Forgetting**
   The brain continuously integrates new experiences via prediction-error gating and sleep-like replay. Continual fine-tuning of LLMs remains brittle.

These gaps prevent current systems from achieving the exponentially accelerated learning curriculum seen in biological development, where after a critical mass of primitives is learned, novel compositions are understood zero-shot.

## Decision

We will explore an architecture codenamed **HUM-GPT** (Hippocampal Unified Memory for Generative Pre-trained Transformers) that instantiates a dual-component memory system:

- **Fast Hippocampal Indexer:** A sparse, compositional binding module that stores episodic experiences as structured graph triples, gated by prediction error.
- **Slow Cortical Generative Model:** A Transformer-based generative model that is trained via offline hippocampal replay to extract schemas and perform constructive recall.
- **Ephemeris Gating:** Forward-pass signals that modulate encoding strength based on novelty, analogous to neuromodulatory prediction error.

The system will operate in three phases:
1. **Online encoding** — new experiences are bound compositionally; only high-error events are stored in detail.
2. **Offline consolidation** — a "sleep" phase replays episodic traces, training the cortical model to reconstruct and abstract.
3. **Inference** — queries trigger schema-guided generative reconstruction, filling missing information rather than relying on exact retrieval.

### 6W1H Integration

The architecture is further grounded by mapping the 6W1H interrogative framework directly onto Transformer tensor operations:

| Interrogative | Layer | Variable | Tensor Component |
|---|---|---|---|
| What, Who | Constant: 0 (Ground) | X | Query Vector (Q) — identity assertion |
| Where, Which | Argument: 1 (Boundary) | Y | Key Vector (K) — domain constraints |
| When, Why | Potential: n (Dynamic) | Z | Value Vector (V) — temporal/causal energy |
| How | Transformation: i (Execution) | § | Attention Matrix & Output Projection |

The recursive feedback loop (§ → X_new = X_old + §) mirrors the Transformer residual stream, enabling induction-head-like self-modelling.

## Alternatives Considered

| Approach | Advantages | Disadvantages |
|---|---|---|
| **Standard RAG + Transformer** | Simple, mature, scalable retrieval | No compositional binding, no consolidation, no generative gap-filling; fragile to distribution shift |
| **Hippocampal replay + generative memory (HUM-GPT)** | Zero-shot composition, continual learning, accelerated curriculum, constructive recall | Increased architectural complexity, requires offline/sleep phase orchestration, higher initial engineering cost |

## Consequences

- **Positive:** Opens a path toward systems that genuinely understand novel compositions of known primitives. Enables a programmable curriculum that collapses biological developmental timelines into silicon-speed replay.
- **Negative/Risks:** The dual-phase training loop complicates deployment. The schema extraction process may be unstable. Evaluation metrics for "constructive recall" are immature.
- **Mitigations:** Start with a synthetic grid-world environment where ground-truth compositional primitives are known; gradually scale to language. Use the G/Y/R trust-gating system to detect and bound unstable outputs.
