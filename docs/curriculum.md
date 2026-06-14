# HUM-GPT × 6W1H — Developmental Curriculum Specification

## Overview

The curriculum implements a **programmatically accelerated** version of human cognitive development. Biological development spans ~25 years, constrained by physical processes (myelination, synaptic growth, metabolic limits). In a computational system, we can scale the clock: replay at silicon speed, gradient updates batched, critical periods shrunk to thousands of steps. The same dependency ordering is preserved — no learning abstract logic before sensory grounding.

## Biological Timeline → Computational Mapping

### Human Cognitive Development Stages

| Stage | Approx. Age | Neural Hallmarks | Cognitive Hallmarks |
|---|---|---|---|
| **Sensorimotor / Brainstem-Limbic Primacy** | 0–2 | Rapid synaptogenesis, brainstem & limbic myelin mature early, cortical layers still wiring. Thalamocortical loops forming. | No symbolic thought; purely egocentric, reward-based learning; object permanence emerges. |
| **Preoperational / Cortical Wiring** | 2–7 | Massive synaptic overproduction in frontal/parietal areas, long-range association fibres myelinating. Hippocampal place/grid cells functional. | Language explosion, symbolic play, but lacks conservation, reversibility. Episodic memory begins (hippocampus matures ~4). |
| **Concrete Operational / Synaptic Pruning** | 7–11 | Pruning accelerates, grey matter thins; white matter increases. Frontal-parietal network for logic. Cerebellum refines motor/cognitive timing. | Logical reasoning about concrete objects, conservation, classification. Schema abstraction begins. |
| **Formal Operational / Cortical Specialisation** | 11–25 | Prefrontal cortex myelination continues into 20s, default mode network integrates. Cortical hubs shift from sensory to association. | Abstract reasoning, counterfactual thinking, systematic planning. Full episodic-to-semantic consolidation matures. |

**Key neurodevelopmental principles:**
- Progression is from **subcortical → limbic → parietal/temporal → prefrontal**, both in myelination and functional connectivity
- Critical periods exist for sensory tuning and are closed by inhibitory maturation (perineuronal nets)
- Sleep architecture changes: infants have more REM (replay-driven?), adults more NREM slow-wave for consolidation
- Synaptic overproduction followed by activity-dependent pruning

## HUM-GPT Curriculum Levels

### Level 0: SENSORIMOTOR (What)
```
Active:   Occipital, Brainstem, Thalamus, Motor
Frozen:   Temporal, Parietal, Limbic, Frontal, Cerebellar
Data:     Raw text → token embeddings only
Loss:     Next-token prediction (standard LM)
6W1H:     What tokens tagged; Q vectors learn identity embeddings
Framework: Standard HF Trainer, no special loss
Advance:  token accuracy > 0.85
Duration: ~1000 steps (vs biological ~2 years, 1M:1 compression)
```

### Level 1: SPATIAL (Where, Which)
```
Unlock:   Parietal, Limbic
Active:   Occipital, Brainstem, Thalamus, Parietal, Limbic, Motor
Data:     Spatial/positional annotations active
Loss:     LM loss + spatial prediction auxiliary
6W1H:     K vectors learn constraint embedding; Where/Which tags route to Parietal
Framework: HF Trainer with custom data collator (adds spatial labels)
Advance:  spatial accuracy > 0.80
Duration: ~2000 steps
```

### Level 2: EPISODIC (When)
```
Unlock:   Temporal (pattern store, no replay yet)
Active:   + Temporal
Data:     Sequences with temporal markers; episodes stored
Loss:     LM + retrieval contrastive loss
6W1H:     V vectors learn temporal energy; When tags route to Temporal
Framework: HF Trainer + replay buffer (no consolidation yet)
Advance:  retrieval precision > 0.75
Duration: ~3000 steps
```

### Level 3: CAUSAL (Why)
```
Unlock:   Frontal, Replay (REM-like enabled)
Active:   + Frontal
Data:     Causal reasoning pairs; replay begins
Loss:     LM + causal + replay reconstruction
6W1H:     Why tags → Limbic energy + Frontal conflict detection
Framework: Custom training loop (wake/sleep phases)
Advance:  causal accuracy > 0.70
Duration: ~5000 steps
```

### Level 4: PROCEDURAL (How)
```
Unlock:   Cerebellar, Replay (NREM-like enabled)
Active:   + Cerebellar
Data:     Procedural/planning sequences
Loss:     LM + planning + schema consolidation
6W1H:     How tags → Frontal planning → Cerebellar refine → Motor execute
Framework: Custom loop with offline consolidation phases
Advance:  planning success > 0.70
Duration: ~5000 steps
```

### Level 5: SELF-MODELLING (Who)
```
Unlock:   Full residual feedback, induction head active
Active:   All compartments; NREM replay for schema abstraction
Data:     Self-referential / meta-cognitive prompts
Loss:     LM + self-consistency + counterfactual
6W1H:     Who tags → Occipital Q + Frontal routing → Residual update
Framework: Full custom loop; continual learning
Advance:  self-consistency > 0.80
Duration: ongoing
```

## Interrogative Development Order

Children acquire interrogative competence in a fixed order that maps onto the myelination timetable:

| Level | Interrogative Mastery | Biological Stage | HUM-GPT Unlock |
|---|---|---|---|
| 0 | What (object identity) | Sensorimotor | Occipital + Brainstem only |
| 1 | Where (spatial) | Preoperational | Parietal K vectors online |
| 2 | When (temporal order) | Episodic memory onset | TemporalExpert V storage enabled |
| 3 | Why (causal) | Concrete operational | Limbic valuation + Thalamus gating |
| 4 | How (procedural) | Formal operational | FrontalRouter + MotorBus execution |
| 5 | Who (self-model recursive) | Mature prefrontal | Full residual feedback + induction head |

## 6W1H → 40 Hz Cycle State Mapping

The 6W1H interrogatives form the state-transition grammar of the 40 Hz inference cycle:

| Cycle State | Interrogative Active | Compartment Primed |
|---|---|---|
| IDLE / SELF-REFERENCE | Who → Who (recursive) | Occipital + residual loop |
| PERCEIVE | What/Where | Occipital + Parietal + Brainstem (position) |
| QUERY | Which? | Thalamus (domain) + Temporal (memory) |
| CANDIDATE_GEN | When/Why? | Limbic (motivation) + Temporal (episodic keys) |
| GATE | Constraint check | Thalamus (doubt) + Frontal (conflict) |
| SETTLE | How? (planning) | Frontal + Cerebellar |
| EMIT | How? (execution) | MotorBus + DPM head |

## Low-Level Biological → Computational Gaps

| Biological Phenomenon | Computational Analog | Gap & Required Abstraction |
|---|---|---|
| **Rapid synaptogenesis (0–2)** → Overproduction then pruning | Random weight expansion then sparsity | Growth-and-prune phase: temporarily add capacity, use salience/usage metric to prune ("mag saturation") |
| **Sequential myelination** → Brainstem to cortex | No equivalent | Gating of long-range attention: early curriculum disables frontal-parietal cross-attention, gradually increases connectome strength |
| **Critical periods for sensory maps** | Pre-training closes equivalent of critical period | Plasticity masks that freeze early layers after "critical window" — Occipital compartment gets trainable/plastic flag that toggles off |
| **Hippocampal episodic memory onset (~4 years)** | No episodic memory before RAG | TemporalExpert silent until curriculum unlocks it (mimicking infantile amnesia) |
| **Sleep-dependent consolidation** | None | Two offline phases: REM-like replay (creative association) and NREM-like replay (schema extraction via sharp-wave ripples) |
| **Pruning and specialisation (7–11)** | Static architecture | mag_saturation metric dismantles rarely-used pattern nodes, reallocating capacity |
| **Prefrontal maturation (11–25)** | No explicit cognitive control | FrontalRouter + MotorBus context-gating mechanism overrides habitual Limbic responses when conflict detected |

## Advancement Metrics

Each level uses a specific metric and threshold to gate progression:

| Level | Metric | Threshold | Min Steps |
|---|---|---|---|
| L0 → L1 | token accuracy | > 0.85 | 500 |
| L1 → L2 | spatial accuracy | > 0.80 | 1000 |
| L2 → L3 | retrieval precision@5 | > 0.75 | 1500 |
| L3 → L4 | causal accuracy | > 0.70 | 2500 |
| L4 → L5 | planning success | > 0.70 | 2500 |

Level transitions are **monotonic** (no skipping) and require minimum steps at each level to prevent premature advancement. Loss spikes at transitions are tolerated (±10% for 50 steps) as new compartments come online.

## Sleep Phase Scheduling

After Level 2, sleep phases are interleaved with wake training:

- **REM-like replay** (Levels 2-3): Random binding, creative association. Higher temperature sampling.
- **NREM-like replay** (Levels 4-5): Schema extraction, sharp-wave ripple simulation. Lower temperature, focused on high-surprise episodes.

Sleep interval: every N wake steps (configurable, default 1000).  
Sleep duration: M replay steps (configurable, default 200).  
Replay type determined by current curriculum level.

## Why Exponential Acceleration Works

Biological development is slow because it relies on physical processes (myelination, synaptic growth) constrained by metabolism. In a computational system:

1. **Replay at silicon speed** — what takes hours of biological sleep happens in milliseconds of GPU time
2. **Gradient updates are batched** — thousands of "experiences" per second
3. **Critical periods are programmable** — not constrained by physical maturation
4. **The schema system bootstraps** — once primitives are learned, new compositions are recognized zero-shot without new gradient updates

The "collapsed" timeline is the same sequence but with each phase's duration shrunk to the minimum required for loss convergence. The dependency ordering (What→Where→When→Why→How→Who) is preserved — this order is logical, not biological.

## Testing Strategy Differences from Conventional Training

| Aspect | Conventional Transformer | HUM-GPT × 6W1H | Testing Strategy |
|---|---|---|---|
| **Weight initialization** | All weights trainable from step 0 | Compartments frozen by level; staged unfreezing | Assert trainable parameter count per level |
| **Loss function** | Single next-token CE loss | Per-interrogative masked loss + replay reconstruction + load balance auxiliary | Check loss components individually |
| **Data flow** | Flat token stream | Tag-conditioned MoE routing; only 2-3 experts active per token | Verify router assignment distribution |
| **Training dynamics** | Monotonic loss decrease | Loss may spike at level transitions (new compartment added) | Allow ±10% loss tolerance for 50 steps post-transition |
| **Sleep phases** | None | Offline replay every N steps after Level 2 | Assert replay loss decreases; no catastrophic forgetting on wake set |
| **Compaction** | Post-training pruning/quantization | Live compaction during training with rollback | Check compaction log; verify rollback on loss spike |
| **Forward pass** | Deterministic | Differential mode: prior vs evidence comparison | Measure surprise correlation with actual errors |
| **Memory** | None (KV cache only) | Episodic store + replay buffer + prior store | Test retrieval precision@k; buffer overflow behavior |
| **Curriculum advancement** | Manual LR scheduling | Automatic: interrogative confidence → metric threshold → unlock | Assert level increases monotonically; no skipping |
| **Auditability** | WandB/TensorBoard scalar logs | Full journal capture: events, coaching signals, compaction, level transitions | Replay journal → deterministic reconstruction of training state |
