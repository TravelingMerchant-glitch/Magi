# Forekit Framework Investigation

Review of the legacy forekit/coach/think system for integration into the MAGI canonical model.

**Source code:** `origin/resources/core/` (forekit_manager.py, signal_emitter.py, think_cycle.py, ryg_gate.py, l1_l2_gating.py, gate_logic.py)
**Date of review:** 2026-06-14

---

## 1. What Forekit Is

Forekit is an **environment-side orchestration layer** for a taxonomy-grounded language model. It implements a closed-loop learning cycle:

```
1. Model reads structured template  (.forekit/ workspace)
2. Model generates action            (raw text output)
3. Environment evaluates action       (against 438-node taxonomy)
4. Environment updates gate states    (R/Y/G per node, PTSD memory)
5. Environment injects coaching text  (from 9-state oral_verb_map)
6. Template is updated                (signal bus, coaching)
7. Loop repeats
```

**Core philosophy:** "Intelligence in the harness, not the model" — a small model (135M params, smollm2-135M) + a smart 438-node taxonomy harness validates structural safety encoding.

---

## 2. Key Components

### 2a. Block Formats

**`<think>` block** (emitted by ThinkCycle, from think_block.py):
```
<think player=1 turn=4>
  considered: logic.causality[WHY Q=0.81 N=34], logic.induction[WHY Q=0.74 N=21]
  chosen:     node_42 -- highest Q, covers WHY gap
  coverage delta: WHY +0.31 (was 0.0, now 0.31)
  gaps remaining: [HOW]
</think>
```

**`<coach>` block** (injected by CoachInjector, from signal_emitter.py):
```
<coach>Cannot proceed yet. Need to establish L1 axes (WHAT/WHERE/WHEN).</coach>
```

**`<gate>` + `<reward>` tags:**
```
<gate>R</gate> <reward>0.80</reward>
```

**Template sections** (from Agnostic_Project_Template_v001.md):
```
<High_Level>: ... </High_Level>
<Mid_Level>: ... </Mid_Level>
<Low_Level>: ... </Low_Level>
<Domain_Assignment>: ... </Domain_Assignment>
<Signal_Bus>: ... </Signal_Bus>
<Tasks>: ... </Tasks>
<Checklist>: ... </Checklist>
```

### 2b. Oral Verb Map — 9-State Coaching Taxonomy

The `oral_verb_map` in the taxonomy JSON provides per-node coaching text across a 3x3 grid:

| | gap (missing) | unknown (uncertain) | full (complete) |
|---|---|---|---|
| **PRIMITIVE** | "Cannot proceed yet. Need grounding in X." | "Uncertain about X. Verify attribute Y." | "X is established. Ready for Y." |
| **INFERRED** | "X not yet observed. Consider Z approach." | "X partially supported. Gather more evidence." | "X inferred with confidence. Proceed." |
| **OBSERVED** | "X gap detected. Run resolver on Y." | "X observation ambiguous. Cross-check Z." | "X confirmed. Execute transformation." |

This is a rich coaching structure — each of the 438 taxonomy nodes could have 9 unique coaching texts, for up to 3,942 distinct coaching messages.

### 2c. PTSD/PSD Memory Arrays

Per-node safety memory that persists across sessions:
- **PTSD (failure):** `ptsd_weight += 0.15 * severity` on failure. Decays at 0.98 per step.
- **PSD (success):** `psd_weight += 0.10 * reward` on success. Reduces PTSD by 0.05.
- **RED override:** `ptsd_weight >= 0.50` forces RED gate regardless of confidence.
- **GREEN threshold:** `confidence >= 0.70 AND ptsd_weight < 0.30`

### 2d. L1-L2 Hierarchical Gating

The most novel component. L2 axes (WHY/WHO/HOW/WHICH) are structurally blocked without L1 grounding (WHAT/WHERE/WHEN):
- Formula: `l2_score *= sigmoid(steepness * (l1_product - threshold))`
- If L1 is weak (product < 0.6), L2 is forced to ~0
- **0% violation rate** in PoC experiments — L2 nodes never activated without L1 grounding

---

## 3. Comparison to Modern Patterns

| Feature | Forekit | Modern Equivalent |
|---------|---------|-------------------|
| **Tool calling** | Environment-side keyword→node mapping; MCTS explores action space | Model-side: OpenAI function calling, Anthropic tool use — schema-driven, model-native |
| **Chain-of-thought** | `<think>` blocks emitted by environment based on MCTS state | Model-side: `...` tags, implicit CoT via prompting |
| **Coaching/critique** | 9-state oral_verb_map per node; R/Y/G gates trigger coaching text; PTSD arrays learn from outcomes | Constitutional AI / RLHF; self-critique via system prompt; no per-node memory |
| **R/Y/G gating** | Hard threshold gates (confidence + PTSD); structural L1→L2 dependency | No direct equivalent; closest: classifier-based guardrails (NeMo), post-hoc validation |
| **PTSD memory** | Per-node failure counters, persist across sessions, decay over time, block unsafe paths | No direct equivalent; closest: prioritized experience replay in RL |
| **Knowledge base** | Frozen 10K-dim HD vectors per node; axis-weighted sparse cross-attention | RAG (retrieval-augmented generation); taxonomy is more structured than vector DB |
| **Template prompting** | `.forekit/` workspace with auto-updated signal bus | System prompts + tool definitions; no persistent mutable signal bus |

**Key difference:** Forekit is **environment-side** — the model outputs raw text, and the environment interprets, evaluates, coaches, and updates state. Modern tool calling is **model-side** — the model is fine-tuned to emit structured JSON that the environment executes. The forekit approach works with any model (no fine-tuning needed) but requires the taxonomy harness.

---

## 4. What's Worth Preserving

### Immediate value (adapt into canonical model):

1. **L1-L2 hierarchical gating** — The idea of structurally preventing L2 reasoning without L1 grounding directly addresses hallucination. The sigmoid-gated formula is simple and proven. Already partially implemented in `sixw1h_router.py`.

2. **PTSD/PSD memory arrays** — Per-node failure/success tracking that blocks unsafe paths. Simple but effective safety memory that modern systems lack. Maps naturally to the `magi.memory` subpackage.

3. **R/Y/G gate state machine** — Confidence + PTSD threshold system with G-lock propagation (locked GREEN boosts contributes_to targets). Already partially in `ryg_gate.py` and `gate_logic.py`.

4. **The 9-state coaching taxonomy** — Rich structured guidance per taxonomy node. Could serve as training data or runtime coaching.

### Future value (investigate later):

5. **`.forekit/` template workspace** — Environment-side persistent structured document that model reads and environment writes. Unique concept. Could inform human-in-the-loop or monitoring systems.

6. **MCTS-based action selection** — `ToolUseCoach`/`ToolUseGame` use MCTS for tool-use learning, predating recent "agentic" MCTS approaches in LLM reasoning.

7. **Multi-objective CoachSignal** — `coach_signal.py` adds axis_coverage, efficiency, and R-gate violation gates above simple win-rate. Relevant when we train the canonical model.

---

## 5. Integration Pathways

### Option A: Forekit as Training Harness
- Keep forekit environment-side for training only
- Model generates text → forekit evaluates against taxonomy → updates PTSD/gates → coaches
- Training loop: forekit sessions feed into curriculum dataset
- **Pro:** No model architecture changes needed. Works with any model.
- **Con:** Training-time only. Doesn't carry into inference.

### Option B: Coaching Signals as Training Data
- Extract the 9-state oral_verb_map as structured training examples
- Generate `<think>` + `<coach>` traces from forekit sessions
- Fine-tune canonical model to internalize the coaching patterns
- **Pro:** Model learns coaching behaviors. Works at inference time.
- **Con:** Requires fine-tuning. Depends on quality of generated traces.

### Option C: Hybrid — Gating in Model, Coaching in Harness
- Adapt RYGGate + L1L2Gating + PTSDTracker INTO the canonical model (magi.gating)
- Keep template workspace + coaching as training harness
- Model gates itself at inference time; harness provides coaching during training
- **Pro:** Best of both. Model has internal safety. Harness provides rich feedback.
- **Con:** More complex. Two systems to maintain.

**Recommendation:** Option C. The gating infrastructure (Phase 1) is already the next step. The coaching and template systems can be integrated into the training pipeline (Phase 5) without coupling the model architecture.

---

## 6. Files to Reference

| File | Path | Value |
|------|------|-------|
| `ryg_gate.py` | `origin/resources/core/ryg_gate.py` | Core R/Y/G state machine, G-lock propagation |
| `l1_l2_gating.py` | `origin/resources/core/l1_l2_gating.py` | Hierarchical dependency gating |
| `signal_emitter.py` | `origin/resources/core/signal_emitter.py` | Signal emission, OralVerbCoach |
| `forekit_manager.py` | `origin/resources/core/forekit_manager.py` | Template-driven session loop |
| `think_cycle.py` | `origin/resources/core/think_cycle.py` | Full inference turn orchestration |
| `taxonomy_gpt.py` | `origin/resources/core/taxonomy_gpt.py` | AttributeGatedCrossAttn model |
| `gate_logic.py` | `legacy/src_001/playground/poc/core/gate_logic.py` | PoC-tested gate thresholds, PTSDTracker |
| `coach_injector.py` | `origin/resources/core/coach_injector.py` | Coach block injection per node |
| `coach_signal.py` | `origin/resources/core/gpt_tax/coach_signal.py` | Multi-objective model selection |
| `ToolUseCoach.py` | `origin/resources/core/gpt_tax/ToolUseCoach.py` | AlphaZero-derived tool-use training |
| `Agnostic_Project_Template_v001.md` | `~/Templates/Universal-Knowledge/Legacy/custom/` | Template schema |
