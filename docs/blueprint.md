<!--
# Human-Readable Blueprint Document

Full architecture blueprint for the Magi / HUM-GPT × 6W1H system.
Extracted and synthesized from the DeepSeek conversation exports (2026-06-14).
-->
---
blueprint:
  meta:
    name: "Magi — HUM-GPT × 6W1H"
    version: "0.1.0"
    status: "design"
    created: "2026-05-23"
    updated: "2026-06-14"
    authors: ["HUM-GPT Team"]
    license: "MIT"

  architectural_method: "layered"

  context:
    problem_statement: >
      Current Transformer + RAG systems lack compositional binding, active
      consolidation, generative reconstruction, and lifelong integration.
      Biological hippocampal-cortical memory achieves these via dual-system
      architecture with offline replay. The 6W1H interrogative framework
      provides a canonical decomposition of cognition into Identity→Boundary→
      Catalyst→Transformation, mappable directly onto Q/K/V/Attention tensors.
    business_goals:
      - "Enable zero-shot compositional understanding in language models"
      - "Achieve exponentially accelerated curricula (biological years → compute hours)"
      - "Provide full audit trail for every model decision via G/Y/R coaching journal"
    technical_goals:
      - "Implement 8-compartment brain-mapped MoE with interrogative-conditioned routing"
      - "Build sleep/wake replay consolidation loop with REM/NREM phases"
      - "Integrate trust-gated forward pass with dual-pass D/P/M assertions"
      - "Achieve live weight compaction during training with safety rollback"
      - "Maintain HF ecosystem compatibility (PretrainedConfig, PreTrainedModel, Trainer)"
    constraints:
      - "Must integrate with HuggingFace Transformers ecosystem"
      - "Unsloth for localized training (optional but preferred)"
      - "Python >=3.11, PyTorch >=2.1"
      - "Consumer GPU viable for tiny/small configs (via LoRA/QLoRA + 4-bit)"
    stakeholders: []
    users: []

  principles:
    - name: "Biological Grounding"
      description: "Every component maps to a brain structure with documented function. Architecture deviations from biology must be explicit and justified."
    - name: "Interrogative Determinism"
      description: "The 6W1H framework (What/Who→Q, Where/Which→K, When/Why→V, How→Attention) is the canonical decomposition of every forward pass."
    - name: "Trust-Gated Execution"
      description: "No token proceeds through the full compartment stack without passing dual-pass D/P/M assertions. G/Y/R status gates routing."
    - name: "Full Auditability"
      description: "Every event — coaching signals, level transitions, compaction actions, trust changes — is captured in structured JSONL journal."
    - name: "Curriculum Before Scale"
      description: "Developmental staging (L0→L5) is the architecture. Compartments unlock in biological order; no skipping."

  structure:
    layers:
      - name: "presentation"
        description: "CLI entry points, training scripts, evaluation scripts"
        components:
          - "scripts/train_with_curriculum.py"
          - "scripts/train_hum_gpt.py"
          - "scripts/eval_interrogative.py"
          - "scripts/replay_demo.py"
          - "scripts/interrogative_loop.py"
      - name: "application"
        description: "Orchestration — curriculum controller, cognitive signal bus, training loop"
        components:
          - "magi/curriculum/controller.py"
          - "magi/signal_bus/cognitive_signal_bus.py"
          - "magi/training/live_compactor.py"
      - name: "domain"
        description: "Core model — compartments, MoE router, interrogative attention, memory, differential"
        components:
          - "magi/model/compartments/*.py (8 experts)"
          - "magi/model/moe/router.py"
          - "magi/model/attention/interrogative_attention.py"
          - "magi/memory/consolidation.py"
          - "magi/differential/surprise.py"
          - "magi/trust/engine.py"
      - name: "infrastructure"
        description: "Config, tokenization, journaling, grounding, utilities"
        components:
          - "magi/config/configuration.py"
          - "magi/tokenization/interrogative_tokenizer.py"
          - "magi/journal/journal_capture.py"
          - "magi/grounding/anatomical.py"
          - "magi/utils/checkpointing.py"

    packages:
      - name: "src/magi/"
        description: "Main package root"
        subpackages:
          - name: "config"
            description: "Configuration dataclasses, presets, YAML/JSON configs"
            modules:
              - "configuration.py"
              - "compartment_spec.py"
              - "curriculum_config.py"
              - "differential_config.py"
              - "replay_config.py"
              - "presets.py"
          - name: "tokenization"
            description: "Interrogative tokenizer, WH lexicon, tag vocab, data collator"
            modules:
              - "interrogative_tokenizer.py"
              - "wh_lexicon.py"
              - "tag_vocab.py"
              - "data_collator.py"
          - name: "model"
            description: "HUM-GPT model, compartments, MoE, attention, output heads"
            modules:
              - "modeling_hum_gpt.py"
          - name: "model/compartments"
            description: "8 brain-compartment expert modules"
            modules:
              - "base.py"
              - "occipital.py"
              - "brainstem.py"
              - "thalamus.py"
              - "temporal.py"
              - "parietal.py"
              - "limbic.py"
              - "frontal.py"
              - "cerebellar.py"
              - "motor.py"
          - name: "model/moe"
            description: "Mixture-of-Experts routing and load balancing"
            modules:
              - "router.py"
              - "load_balancer.py"
              - "expert_registry.py"
          - name: "model/attention"
            description: "6W1H-decomposed attention and connectome attention"
            modules:
              - "interrogative_attention.py"
              - "connectome_attention.py"
          - name: "model/output"
            description: "DPM-gated output head and sampling"
            modules:
              - "dpm_head.py"
              - "sampling.py"
          - name: "memory"
            description: "Episodic store, replay buffer, consolidation loop, schema extraction"
            modules:
              - "episodic_store.py"
              - "replay_buffer.py"
              - "consolidation.py"
              - "schema_extractor.py"
              - "sleep_scheduler.py"
          - name: "differential"
            description: "Predictive coding: prior store, surprise computation, trust updating"
            modules:
              - "prior_store.py"
              - "surprise.py"
              - "trust_updater.py"
          - name: "curriculum"
            description: "Developmental staging, interrogative stack, metrics, critical periods"
            modules:
              - "interrogative_stack.py"
              - "controller.py"
              - "metrics.py"
              - "critical_period.py"
          - name: "trust"
            description: "Trust-gated axiomatic engine with dual-pass D/P/M assertions"
            modules:
              - "assertions.py"
              - "engine.py"
          - name: "engine"
            description: "Deterministic state engine (X→Y→Z→§→X')"
            modules:
              - "state_engine.py"
          - name: "signal_bus"
            description: "40 Hz cognitive signal bus, cycle state machine, coaching signals"
            modules:
              - "cognitive_signal_bus.py"
              - "cycle_state.py"
              - "coaching.py"
          - name: "grounding"
            description: "Anatomical invariants, domain resolver"
            modules:
              - "anatomical.py"
              - "domain_resolver.py"
          - name: "journal"
            description: "Structured event logging, coaching trail, PTSD gap tracking"
            modules:
              - "journal_capture.py"
              - "pt_gap_tracker.py"
          - name: "training"
            description: "Live compactor, Unsloth wrapper"
            modules:
              - "live_compactor.py"
              - "unsloth_wrapper.py"
          - name: "data"
            description: "Curriculum-aware dataset"
            modules:
              - "curriculum_dataset.py"
          - name: "utils"
            description: "EMA tracker, circadian clock, checkpointing"
            modules:
              - "ema_tracker.py"
              - "circadian.py"
              - "checkpointing.py"

  components:
    - id: "comp-001"
      name: "TrustGatedAxiomaticEngine"
      type: "service"
      layer: "domain"
      description: "Per-token dual-pass trust accumulation engine. Runs forward (D→P→M) and inverse (M→P→D) assertions per axis (X/Y/Z/i), accumulating trust weights via W = λW + α(F×I). Maps accumulated weight to G/Y/R traffic-light status."
      responsibilities:
        - "Compute 3-axis assertions (Deterministic, Probabilistic, Morphological) for each token"
        - "Accumulate trust weight vector via discounted residual formula"
        - "Emit G/Y/R trust status per axis"
        - "Gate token routing based on trust status"
      dependencies: ["comp-002"]
      interfaces: ["process_and_accumulate_level(level, input_data) -> TrustSignature"]
      technologies: ["Python", "PyTorch"]

    - id: "comp-002"
      name: "DeterministicStateEngine"
      type: "service"
      layer: "domain"
      description: "Executes the recursive state transformation X→Y→Z→§→X' mapping the 6W1H pipeline to tensor operations. Q=Identity, K=Boundary, V=Catalyst, Attention=Transformation, Residual=Feedback."
      responsibilities:
        - "_constant_0_query() → X (What/Who identity → Q vector)"
        - "_argument_1_key(env) → Y (Where/Which boundary → K vector)"
        - "_potential_n_value(triggers) → Z (When/Why catalyst → V vector)"
        - "transform_i_operator() → § (How transformation → Attention + Output)"
        - "_recursive_feedback_loop(§) → X_new = X_old + § (Residual)"
        - "Track accumulated_who dict (self-model emergence)"
      dependencies: []
      interfaces: ["transform_i_operator(env_context, temporal_triggers) -> StateSignature"]
      technologies: ["Python", "PyTorch"]

    - id: "comp-003"
      name: "CognitiveSignalBus"
      type: "service"
      layer: "application"
      description: "40 Hz orchestrator. Runs the 8-state inference cycle (IDLE→PERCEIVE→QUERY→CANDIDATE_GEN→GATE→SETTLE→EMIT→SELF_REFERENCE), wires compartments together, updates EMA doubt/salience/conflict, emits coaching signals, manages development level."
      responsibilities:
        - "Execute 8-state cycle per tick"
        - "Route tokens through active compartments based on curriculum level"
        - "Update EMA doubt/salience/conflict per domain"
        - "Emit coaching signals (G/Y/R) via journal"
        - "Manage developmental stage transitions"
        - "Run fast balance loop (200 Hz cerebellar correction)"
      dependencies: ["comp-001", "comp-002", "comp-004"]
      interfaces: ["tick(token_ids, token_confidence, vestibular_input, proprio_input) -> Dict"]
      technologies: ["Python", "PyTorch"]

    - id: "comp-004"
      name: "HumGPTForCausalLM"
      type: "service"
      layer: "domain"
      description: "Main HF PreTrainedModel subclass. Wraps 8 compartments, MoE router, interrogative attention, DPM output head. Supports trust-gated forward pass and differential predictive coding mode."
      responsibilities:
        - "Token embedding → compartment processing → output logits"
        - "Trust-gated routing (GREEN=full, YELLOW=restricted, RED=blocked)"
        - "Differential mode: prior vs evidence comparison"
        - "HF-compatible save/load with curriculum state"
      dependencies: ["comp-001", "comp-003"]
      interfaces: ["forward(input_ids, attention_mask, interrogative_tags, confidence_mask, labels) -> outputs"]
      technologies: ["Python", "PyTorch", "HuggingFace Transformers"]

  dependencies:
    external_pypi:
      - name: "torch"
        version: ">=2.1"
        purpose: "Core tensor computation, SDPA attention, torch.compile"
      - name: "transformers"
        version: ">=4.36"
        purpose: "PretrainedConfig, PreTrainedModel, Trainer base classes"
      - name: "accelerate"
        version: ">=0.25"
        purpose: "Multi-GPU, FSDP, mixed precision"
      - name: "datasets"
        version: ">=2.16"
        purpose: "Streaming datasets with interrogative fields"
      - name: "peft"
        version: ">=0.8"
        purpose: "LoRA adapters per compartment"
      - name: "bitsandbytes"
        version: ">=0.41"
        purpose: "8-bit Adam, 4-bit quantization"
      - name: "structlog"
        version: ">=24.1"
        purpose: "Structured JSON journal for coaching/trust/compaction audit"
    internal_packages:
      - path: "src/magi/"
        description: "Main package"
    system_libraries: []
    build_tools: ["poetry", "ruff", "mypy", "pytest"]
    test_frameworks: ["pytest", "hypothesis"]

  quality_attributes:
    performance:
      expected_load: "tiny (~10M params) on consumer GPU, base (~200M) on multi-GPU"
      response_time_ms: 0
      throughput: ""
    security:
      threat_model: ""
      mitigation: []
    scalability:
      strategy: "MoE expert sharding via DeepSpeed-MoE for 8+ compartments across devices"
    maintainability:
      code_coverage_target: 80
      documentation_target: "README + docstrings + blueprint + specs"
    reliability:
      expected_uptime: ""
      backup_strategy: "Checkpointing with full curriculum state + journal + compaction log"

  decisions:
    - id: "ADR-001"
      title: "Adopt HUM-GPT dual-system architecture over standard RAG"
      status: "proposed"
      context: "Standard RAG lacks compositional binding, active consolidation, generative reconstruction, and lifelong integration."
      decision: "Build HUM-GPT with fast hippocampal episodic indexer + slow cortical generative model + offline replay consolidation."
      consequences: "Zero-shot composition, continual learning, accelerated curriculum; cost of increased complexity and sleep-phase orchestration."

    - id: "ADR-002"
      title: "Ground architecture in 6W1H interrogative framework"
      status: "proposed"
      context: "Need a canonical decomposition of cognitive operations onto tensor operations."
      decision: "Map What/Who→Q, Where/Which→K, When/Why→V, How→Attention, Residual→Recursive Feedback. Use this as the state-transition grammar for the 40 Hz cycle."
      consequences: "Deterministic, auditable state machine. Interrogative curriculum maps to biological development order (What→Where→When→Why→How→Who)."

    - id: "ADR-003"
      title: "Use trust-gated forward pass (G/Y/R)"
      status: "proposed"
      context: "Need safety mechanism to prevent hallucination and semantic drift during recursive state accumulation."
      decision: "Implement dual-pass D/P/M assertions per axis with accumulated trust weight formula W = λW + α(F×I). Gate token routing by G/Y/R status."
      consequences: "Tokens with RED trust are blocked from full compartment processing. Full audit trail for every gating decision."

---
