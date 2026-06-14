<!--
## How to Use

1. **Machine parsing** – extract the YAML frontmatter (between the `---` lines) using any YAML library.
2. **Human editing** – edit the YAML section directly, or use the markdown notes below for reference.
-->
---
# ============================================
# PROJECT TEMPLATE - VERSION-0.2
# ============================================

project:
  metadata:
    files:
      - path: "docs/PROJECT.md"
        comment: "This file — project overview, state, goals, milestones, open considerations"
      - path: "docs/index.md"
        comment: "Sectioned documentation index"
      - path: "TODO.md"
        comment: "Front-facing phased task tracker (7 phases)"
      - path: "docs/proglog.md"
        comment: "Append-only progress log of completed/removed TODO items"
      - path: "docs/benchmarks/benchmark_spec.md"
        comment: "21 benchmark specifications across 6 categories"
      - path: "docs/diffs/variant_comparison.md"
        comment: "Preemptive architectural diffs between all variants"
      - path: "docs/taxonomy_mapping.md"
        comment: "uni_router taxonomy x state mapping for fine-tuning"
      - path: "README.md"
      - path: "pyproject.toml"

  state:
    high_level:
      label: "#[PROJECT ABSTRACT/PREAMBLE]"
      lines:
        - "Magi: HUM-GPT × 6W1H — A biologically-inspired Transformer architecture"
        - "pairing a fast hippocampal episodic indexer with a slow cortical generative"
        - "model, grounded by the 6W1H interrogative framework mapped onto Q/K/V/Attention"
        - "tensor operations. Features 8 brain-compartment MoE routing, dual-pass trust"
        - "gating (G/Y/R), frozen taxonomy cross-attention, sleep/wake replay consolidation,"
        - "and a developmental curriculum from L0 (Sensorimotor) to L5 (Self-Modelling)."
        - "Three predecessor variants are preserved as standalone reference implementations."
        - "The canonical model targets HF compatibility via the transformers 'add a new model'"
        - "cookiecutter template pattern."
    mid_level:
      label: "#[CURRENT CONTEXT,CONSTRAINTS,ACTIVE PHASE]"
      lines:
        - "Phase: P0→P0.5→P1→P2→P3→P4→PX(specs) complete. P5 active (checkpoint pipeline)."
        - "V0: 28/28 ✅. V1+V2: 6W1H thesis confirmed (530× learning per step vs random)."
        - "V3-L0→L3: All 4 curriculum tiers verified (-44% to -47% loss per tier)."
        - "5 critical fixes applied: save/load, MoE aux loss, Thalamus, MotorBus, trust gating."
        - "Tokenizer: 4096 vocab, OOV→UNK, causal WHY detection. Config: config_tiny() at 9.91M params."
        - "Data: 10,125 tagged QA records (ScienceQA, CommonsenseQA, MMLU, World History, Psychology)."
        - "Throughput: ~100-120 tok/s real (CPU, B=4×128, 9.91M params). 389 tok/s on 200-step smoke test."
        - "Training script: train_base_v3.py with curriculum staging, checkpointing, model cards."
        - "Verification harness: verify_checkpoint.py (5 checks: save/load, loss, forward, gen, card)."
        - "Full L0→L3 training (5000 steps): estimated ~2-6h CPU. Pending launch."
    low_level:
      label: "#[STRATEGIES,METHODS,TODO-REFS]"
      lines:
        - "Strategy: Variant-first. Preserve working predecessor code as standalone"
        - "documented variants BEFORE adapting into canonical model. Each variant shares"
        - "no code with canonical — prevents coupling between experimental lineages."
        - "Method: HF 'add a new model' cookiecutter template for canonical model structure."
        - "Method: Mixtral aux loss formula for MoE load balancing (borrow, don't reinvent)."
        - "Method: Custom 3-level MoE router (tag → connectome → trust) — compartments are"
        - "full sub-networks, not interchangeable FFNs."
        - "Method: Frozen taxonomy as hard prior (register_buffer, not nn.Parameter)."
        - "TODO refs: TODO.md (7 phases), docs/plans/PLAN.md, docs/proglog.md"
    links:
      label: "#[KEY_PATHS]"
      lines:
        - "docs/index.md — Full documentation index (active specs, assessment, reference, variants)"
        - "docs/ADR.md — Architecture Decision Record"
        - "docs/abstract.md — HUM-GPT × 6W1H abstract"
        - "docs/blueprint.md — Full architecture blueprint (22 subpackages)"
        - "docs/curriculum.md — L0-L5 developmental staging"
        - "docs/6w1h_trust_engine.md — Trust-gated axiomatic engine"
        - "docs/differential_mode.md — Predictive coding in forward pass"
        - "docs/cognitive_signal_bus.md — 40 Hz inference cycle"
        - "docs/variant_assessment.md — Alpha-Tax Transformer analysis"
        - "docs/legacy_assessment.md — Origin resources inventory"
        - "docs/repo_synthesis.md — Complete asset inventory + lineage"
        - "docs/taxonomy_mapping.md — Taxonomy weights for fine-tuning"
        - "docs/diffs/variant_comparison.md — Architectural diffs between variants"
        - "docs/benchmarks/benchmark_spec.md — 21 benchmark specifications"
        - "docs/proglog.md — Permanent progress log"
        - "src/magi/variants/ — 3 preserved standalone variants"
        - "src/magi/model/modeling_hum_gpt.py — HF-compatible model skeleton"
        - "data/taxonomy/uni_router.json — 435-node taxonomy (2MB)"
        - "data/taxonomy/uni_router_state.json — Domain intersection weights (1.1MB)"
        - "origin/resources/ — Forekit/coach/think legacy modules"
        - "legacy/ — Archived predecessor code (src_000, src_001)"
        - "docs/6w1hDocuments/ — 6W1H theory documents + dataset mappings"
        - "docs/examples/brain_compartments.md — Compartment Python tutorial"

  deps:
    packages_stack_langs:
      label: "[PACKAGES/STACK/LANGS]"
      items:
        - "Python >=3.10 — primary language"
        - "PyTorch >=2.1 — tensor computation"
        - "HuggingFace Transformers >=4.36 — PretrainedConfig, PreTrainedModel, GenerationMixin"
        - "Unsloth (optional) — fast LoRA/QLoRA kernels"
        - "pip install -e . — editable install (poetry blocked in headless env by DBus/keyring)"
    tools_scripts_debug_utils:
      label: "[TOOLS/SCRIPTS/DEBUG-UTILS]"
      items:
        - "pip + pyproject.toml — dependency management and build (poetry not usable in this env)"
        - "Ruff — linting and formatting"
        - "pytest + hypothesis — property-based testing"
        - "structlog — structured JSON journaling"
        - "FAISS-cpu — episodic memory vector search (optional)"
        - "bitsandbytes — 8-bit Adam, 4-bit quantization"

  goals:
    items:
      - id: "G1"
        description: "Document the HUM-GPT × 6W1H architecture completely"
        status: "DONE — 15+ spec docs, 5 assessment docs, 21 benchmark specs, variant catalog"
        subitems:
          - "ADR, abstract, blueprint, curriculum, trust engine, differential mode, cognitive signal bus"
          - "Variant assessment, legacy assessment, repo synthesis, taxonomy mapping"
          - "3 variant modules preserved with registry, HF model skeleton running"
      - id: "G2"
        description: "Adapt gating infrastructure from v003 experiments"
        status: "DONE — Phase 1 complete (4 modules adapted, verified)"
      - id: "G3"
        description: "Implement MoE core with 3-level routing"
        status: "DONE — Phase 3 complete (17/18 files, 6.76M params, model wired)"
      - id: "G4"
        description: "Verify 6W1H curriculum training: V0→V3"
        status: "DONE — V0✅ V1✅ V2✅ V3-L0✅ V3-L1✅ V3-L2✅ V3-L3✅. L0→L3 base model verified."
        subitems:
          - "V0: 28/28 pipe verification. V1: Random data = no learning."
          - "V2: Real 6W1H data = 53% loss drop. Core thesis proven."
          - "V3-L0: Entity grounding -44.4%. V3-L1: +Parietal -46.7%, trust inheritance confirmed."
          - "V3-L2: +Temporal -47.3%, compartment specialization emerging."
          - "V3-L3: +Limbic -47.0%, 6 compartments, L0→L3 curriculum complete."
          - "Next: full training run with checkpointing, then TinyStories/conversational post-curriculum."
      - id: "G5"
        description: "Investigate forekit framework for tool-call and coaching integration"
        status: "DONE — forekit_investigation.md + runtime_training_loop.md + legacy_dictgen_system.md written"
      - id: "G6"
        description: "Optimize training pipeline: < 2h full curriculum CPU"
        status: "IN PROGRESS — ~100-120 tok/s measured on 9.91M params (CPU). 5000-step L0→L3 estimated ~2-6h. Prior 1.1h projection was for 6.76M model on synthetic data; real model is larger with QA data."
        subitems:
          - "V0-V3 complete. Smoke test: 200 steps, 389 tok/s (misestimated — per-step tracking now fixed)."
          - "Real throughput: ~100-120 tok/s (B=4×128, 9.91M params, full compartment pipeline)."
          - "Checkpoint pipeline built: save_pretrained works, from_pretrained loads 115/115 keys."
          - "GGUF conversion + training: Phase 5c (pipeline exists, untested for HumGPT)"
          - "Unsloth LoRA: installed, CPU fallback via training_engine.py"
      - id: "G7"
        description: "Benchmark against comparable models (llm.c GPT-2 124M: 90min/8×A100, HellaSwag 29.9%)"
        status: "PLANNED — comparison framework in curriculum_scoping.md. Post-curriculum training spec defines G1-G7 grading."
      - id: "G8"
        description: "Post-curriculum conversational & creative training"
        status: "PLANNED — post_curriculum_training.md defines TinyStories, multi-turn, output grading G1-G7, untagged generalization"

  plans:
    active_plan:
      label: "#[ACTIVE_PLAN]"
      reference: "TODO.md"
      status: "[TODOS: ~60 DONE, ~15 PENDING]. P0-P4 complete. P5a active (checkpoint pipeline built, full run pending). P5c in_progress (C1✅ save/load, C2+C3 pending)."
      lines:
        - "Phase 0: Foundation — DONE"
        - "Phase 0.5: Packaging, Env & MoE Analysis — DONE"
        - "Phase 1: Gating Infrastructure — DONE (4 modules adapted, verified)"
        - "Phase 2: Signal Bus & Journal — DONE (4 modules adapted; bus wiring deferred to Phase U)"
        - "Phase 3: MoE Core & HF Compatibility — DONE (17/18 files, 9.91M params, all compartments wired)"
        - "Phase 4: Memory & Consolidation — DONE (5 modules + 3 differential modules)"
        - "Phase X: Formalize Claims — DONE (6 specs written, 2 deferred)"
        - "Phase 5a: Checkpoint Pipeline — ACTIVE (5 critical fixes✅, data pipeline✅, train script✅, verify script✅, full run pending)"
        - "Phase 5b: Compartment Automation — PLANNED (ExpertRegistry partially wired)"
        - "Phase 5c: Fixes & Conversion — IN PROGRESS (C1✅ save/load, C2 Unsloth guard pending, C3 GGUF pending)"
        - "Phase 5d: Generalist Training — PLANNED (post-checkpoint)"
        - "Phase U: CLI/REPL — DEFERRED (post-generalist)"

  phases:
    - id: 0
      name: "Phase 0 — Foundation"
      status: "completed"
      date: "2026-06-14"
      deliverables:
        - "README.md with architecture diagram, quickstart, variant guide"
        - "docs/index.md sectioned routing"
        - "Canonical path resolution in magi.config"
        - "magi.types — 9 enums + L1/L2 maps + curriculum tables"
        - "3 preserved variants with registry (taxonomy_gpt, brain_moe, cognitive_bus)"
        - "HF model skeleton (HumGPTConfig + HumGPTModel + HumGPTForCausalLM)"
        - "21 benchmark specifications"
        - "Variant comparison diffs, taxonomy mapping doc"
        - "pip install -e . editable install"

    - id: 0.5
      name: "Phase 0.5 — Packaging, Env & MoE Analysis"
      status: "completed"
      date: "2026-06-14"
      deliverables:
        - "docs/moe_compatibility.md — MoE library analysis"
        - "Stub all remaining module files with proper signatures"
        - "Poetry → pip documentation (why pip is used)"
        - "docs/forekit_investigation.md — Forekit framework review"

    - id: 1
      name: "Phase 1 — Gating Infrastructure (v003 adaptation)"
      status: "completed"
      date: "2026-06-14"
      deliverables:
        - "ryg_gate.py, sixw1h_router.py, l1_l2_gating.py, gate_logic.py → magi.gating/"
        - "gated_cross_attn.py → magi.model.attention/"
        - "Unit tests for gating modules — PENDING (Phase C5)"

    - id: 2
      name: "Phase 2 — Signal Bus & Journal"
      status: "completed"
      date: "2026-06-14"
      deliverables:
        - "omega_signal_bus.py, coach_injector.py, journal_capture.py, session_promoter.py"
        - "CognitiveSignalBus.tick() wiring — DEFERRED to Phase U (bus runs standalone for now)"
        - "Unit tests — PENDING (Phase C5)"

    - id: 3
      name: "Phase 3 — MoE Core & HF Compatibility"
      status: "completed"
      date: "2026-06-15"
      deliverables:
        - "8 compartment experts, 3-level router, load balancer, expert registry"
        - "TaxonomyCrossAttention, InterrogativeAttention, ConnectomeAttention"
        - "Full HumGPTModel.forward() integrating all subsystems (9.91M params)"
        - "DPMOutputHead + DPMSampler"

    - id: 4
      name: "Phase 4 — Memory & Consolidation"
      status: "completed"
      date: "2026-06-15"
      deliverables:
        - "EpisodicStore, ReplayBuffer, ConsolidationLoop, SleepScheduler"
        - "SchemaExtractor, PriorStore, SurpriseTracker, TrustUpdater"

    - id: 5
      name: "Phase 5 — Training Pipeline & Integration"
      status: "in_progress"
      deliverables:
        - "5 critical fixes: save/load, MoE aux loss, Thalamus, MotorBus, trust gating"
        - "Data pipeline: tag_qa_datasets.py, 10,125 tagged records"
        - "Training script: train_base_v3.py with curriculum staging + checkpointing + model cards"
        - "Verification harness: verify_checkpoint.py"
        - "Full L0→L3 training run — PENDING"
        - "Live compactor, REPL, notebooks — DEFERRED to Phases 5b/U"
        - "REPL interface, notebooks"
        - "End-to-end L0→L5 curriculum run"

  open_considerations:
    label: "#[OPEN CONSIDERATIONS & DECISIONS]"
    items:
      - id: "OC1"
        title: "MoE Architecture Choice"
        description: "Custom multi-path ensemble with gated fusion vs sparse top-k (Mixtral-style). Compartments are full sub-networks with different internal architectures — they don't fit the Mixtral FFN-expert pattern. Borrow aux loss formula, build custom router."
        status: "Analysis pending (docs/moe_compatibility.md)"
      - id: "OC2"
        title: "Bi-Hemispheric Shared Space"
        description: "Probabilistic + deterministic model pair sharing morphological potential. True novelty triggers full assembly; known patterns use SHA lookup for fast inference. Concept from legacy forekit design — needs formal specification."
        status: "Concept identified, not designed"
      - id: "OC3"
        title: "Poetry vs Pip"
        description: "Poetry blocked by DBus/secretstorage keyring on cuda-bindings in this headless environment. pip install -e . works. Document this constraint clearly."
        status: "RESOLVED: pip used, documented"
      - id: "OC7"
        title: "9 Technical Concerns Identified (2026-06-15)"
        description: "C1(save/load) C2(Unsloth GPU) C3(GGUF untested) C4(no benchmarks) C5(0 tests) C6(manual curriculum) C7(rule-based tokenizer) C8(no per-compartment loss) C9(model scale). Phases 5a-5d + C5 + U address all 9."
        status: "TRACKED: see .claude/plans/serialized-puzzling-bengio.md"

  superseded:
    label: "#[SUPERSEDED WORK — ARCHIVAL REASONING]"
    items:
      - id: "S1"
        item: "build_6w1h_dataset.py"
        reason: "sixw1h_dataset_gen.py in training/utils/ does the same thing with taxonomy DAG traversal — higher quality axis vectors. Our script is a simplified subset."
        disposition: "Use sixw1h_dataset_gen.py for training. Keep build_6w1h_dataset.py for quick tests."
      - id: "S2"
        item: "train_with_curriculum.py (DeepSeek extract)"
        reason: "Architecture shifted: compartment MoE, ExpertRegistry, per-compartment training didn't exist when written."
        disposition: "Adapt into CurriculumTrainer. Keep original as archival reference."
      - id: "S3"
        item: "Manual _active_compartments in smoke scripts"
        reason: "ExpertRegistry + CurriculumLevel enum define compartment→level mapping. Manual setting is test harness."
        disposition: "Replaced by Phase 5b.1 (wire ExpertRegistry)."
      - id: "S4"
        item: "Poetry dependency management"
        reason: "DBus/secretstorage blocks in headless environment."
        disposition: "pip install -e . documented. Poetry config preserved for compatible environments."
      - id: "S5"
        item: "Phase 2.6 (Wire bus into model)"
        reason: "Signal bus adds overhead without clear benefit at current training verification stage. Most valuable during multi-turn inference (Phase U)."
        disposition: "Deferred to Phase U. Bus runs standalone."
      - id: "OC4"
        title: "Forekit Framework Integration"
        description: "Legacy forekit implements environment-side orchestration with <think>/<coach>/<tool_call> blocks, PTSD memory, and a 9-state coaching taxonomy. Modern equivalents (OpenAI function calling, Anthropic tool use, ReAct) are model-side. Decision: adapt forekit as training harness, or integrate coaching into canonical model?"
        status: "Under investigation (docs/forekit_investigation.md)"
      - id: "OC5"
        title: "From-Scratch Training Staging"
        description: "How to stage first training runs? Per Pythia/OLMo/SmolLM3 cookbooks: start with WikiText perplexity + BLiMP grammar at tiny scale (~1B tokens), then add ARC/HellaSwag/PIQA at small scale (~10B tokens), then MMLU/GSM8k at base scale. Target datasets per 6W1H Citations mapping: TREC for What/Which, CoNLL for Who/Where/When, PropBank for Why/How."
        status: "Research complete, implementation pending Phase 5"
      - id: "OC6"
        title: "How Far Can 6W1H x ASTE Be Pushed?"
        description: "The 6W1H framework claims universality (Zachman + Cynefin + Category Theory alignment). Can this be empirically measured? Proposed: track per-axis benchmark scores during curriculum training, measure L1→L2 dependency enforcement rates, audit vector activations per brain compartment."
        status: "Benchmark specs defined (B5-B10, B20-B21), measurement framework needs implementation"

  diffs:
    label: "(NEW/MODIFY/REMOVE) #[DIFF-LOGS] #[LATEST_DIFF: 2026-06-14]"
    entries:
      - header: "2026-06-14 (Session 1): Documentation extraction & package staging"
        lines:
          - "NEW: docs/ADR.md, abstract.md, blueprint.md, curriculum.md, 6w1h_trust_engine.md, differential_mode.md, cognitive_signal_bus.md"
          - "NEW: docs/PROJECT.md — filled from template"
          - "NEW: TODO.md — 6-phase plan (50+ items)"
          - "NEW: src/magi/ — 22-subpackage structure with __init__.py stubs"
          - "NEW: src/magi/engine/state_engine.py, src/magi/trust/engine.py, src/magi/trust/assertions.py"
          - "MODIFY: pyproject.toml — populated with real deps, metadata, tool configs"
      - header: "2026-06-14 (Session 2): Legacy assessment & repo synthesis"
        lines:
          - "NEW: docs/legacy_assessment.md, docs/variant_assessment.md, docs/repo_synthesis.md"
          - "MOVED: src/000/ → legacy/src_000/, src/001/ → legacy/src_001/"
          - "NEW: src/magi/gating/ — package created"
      - header: "2026-06-14 (Session 3): Foundation, variants & HF skeleton"
        lines:
          - "NEW: README.md with architecture diagram"
          - "NEW: docs/index.md — sectioned routing"
          - "NEW: src/magi/config/__init__.py — canonical path resolution"
          - "NEW: src/magi/types.py — 9 enums, L1/L2 maps, curriculum tables"
          - "NEW: src/magi/variants/ — registry + 3 preserved variants (taxonomy_gpt, brain_moe, cognitive_bus)"
          - "NEW: src/magi/config/configuration.py — HumGPTConfig (HF PretrainedConfig)"
          - "NEW: src/magi/model/modeling_hum_gpt.py — HF model skeleton"
          - "NEW: docs/examples/brain_compartments.md — Python tutorial"
          - "NEW: configs/presets/tiny.yaml"
          - "MODIFY: TODO.md — restructured to 7 phases, Phase 0 marked complete"
      - header: "2026-06-14 (Session 8): Phase 3 MoE core + dist packaging"
        lines:
          - "NEW: src/magi/model/compartments/ — 10 files (BaseCompartment ABC + 8 experts + MotorBus, 1.9M params)"
          - "NEW: src/magi/model/moe/ — 3 files (MoERouter 3-level gating, LoadBalancer Mixtral aux loss, ExpertRegistry)"
          - "NEW: VERSION.md — version history with full inventory"
          - "NEW: dist/magi-0.1.0.tar.gz — source distribution (441KB)"
          - "VERIFIED: all 9 compartments forward pass, MoE router logits [B,T,C], load balancer aux_loss, expert registry L0→L5"
      - header: "2026-06-14 (Session 7): Phase 2 signal bus + training pipeline discovery"
        lines:
          - "NEW: src/magi/signal_bus/ — 5 files (cycle_state, cognitive_signal_bus, coaching, journal_capture, session_promoter)"
          - "DISCOVERED: src/magi/training/utils/ — 20+ pre-existing files (training_engine, sixw1h_dataset_gen, GGUF, eval, viz)"
          - "VERIFIED: all signal_bus modules, CoachInjector fallback, JournalCapture isolation"
      - header: "2026-06-14 (Session 5): Gating adaptation, tokenizer, model wiring"
        lines:
          - "NEW: src/magi/gating/ — 4 adapted v003 modules (ryg_gate, sixw1h_router, l1_l2_gating, gate_logic)"
          - "NEW: src/magi/tokenization/interrogative_tokenizer.py — rule-based 6W1H tagging via spaCy"
          - "NEW: src/magi/scripts/build_6w1h_dataset.py — dataset assembly pipeline"
          - "NEW: src/magi/utils/runtime_logger.py — standardized runtime logging"
          - "NEW: docs/moe_compatibility.md — MoE library analysis"
          - "NEW: docs/benchmarks/optimization_goals.md — 9 component-attributed goals"
          - "MODIFY: src/magi/model/modeling_hum_gpt.py — gating wired into forward pass"
          - "VERIFIED: all 4 gating modules, tokenizer, dataset builder, gated model forward pass"
      - header: "2026-06-14 (Session 4): Docs infrastructure, benchmarks & packaging"
        lines:
          - "NEW: docs/proglog.md — permanent progress log"
          - "NEW: docs/diffs/variant_comparison.md — architectural diffs (28 features × 4 variants)"
          - "NEW: docs/benchmarks/benchmark_spec.md — 21 benchmark specs"
          - "NEW: docs/taxonomy_mapping.md — uni_router mapping for fine-tuning"
          - "NEW: CITATION.cff"
          - "MODIFY: docs/index.md — added new docs, workflow section"
          - "MODIFY: pyproject.toml — Python >=3.10 (was 3.11), pip documented as primary"
          - "MOVED: uni_router_taxonomy.json → data/taxonomy/uni_router.json"
          - "MOVED: uni_router_state.json → data/taxonomy/uni_router_state.json"
          - "INSTALLED: pip install -e . (editable)"
          - "MODIFY: docs/PROJECT.md — complete rewrite with goals, milestones, open considerations"
---
