#!/usr/bin/env python3
"""
Export a base (PyTorch) model to GGUF for inference (no adapter merge).
Also supports: export pattern brain temporal chain → GGUF (--from-pattern-chain).
"""
import os
import sys
import json
import hashlib
import argparse
import datetime
from pathlib import Path

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Pattern-chain → GGUF export (no PyTorch / GPU required)
# Architecture: morph-omega
#   10 domain blocks, each with attn_k / attn_v / ffn tensors
#   token.embd.weight  — top-N pattern embeddings
#   morph.chain.weight — temporal spawn-chain embeddings
#   output.weight      — domain output projection
# ─────────────────────────────────────────────────────────────────────────────

_EMBD_DIM   = 64       # hidden size
_N_DOMAINS  = 10       # one block per morph-array domain
_TOP_N_PATS = 10_000   # patterns in embedding table
_FFN_MULT   = 4        # ffn_up rows = _EMBD_DIM * _FFN_MULT

# qwen2-compat export constants
_VOCAB_SIZE  = 151936   # Babble/Qwen2 BPE vocab
_N_HEADS     = 4        # attention heads  (head_dim = 64/4 = 16)
_N_KV_HEADS  = 4        # GQA groups (= n_heads → standard MHA)
_ROPE_THETA  = 1000000.0
_RMS_EPS     = 1e-6
_BOS_ID      = 151643
_EOS_ID      = 151645
_PAD_ID      = 151643

_PATTERN_TYPES = [
    "VERB_FUNCTION_MAP", "CLASS_TAXONOMY", "SCRIPT_INGEST", "MORPH_CATALOG",
    "DICTIONARY_TERM", "HIER_INDEX", "KNOWLEDGE_ENTRY", "SPEECH_PATTERN",
    "IO_OBSERVATION", "EXEC_CHAIN", "CONSOLIDATED_TOOL", "TOOL_REGISTRATION",
    "MODULE_DOMAIN", "MEASUREMENT_PATTERN", "ARG_ABSORPTION", "PARENT_GAP",
    "PROBE_PATTERN", "GAP_SIGNAL", "SCRATCH_CANDIDATE", "THOUGHT_CHAIN",
    "WEIGHT_MIX", "TF_WEIGHT", "GGUF_FORMAT",
]
_TYPE_IDX = {t: i for i, t in enumerate(_PATTERN_TYPES)}
_N_TYPES   = len(_PATTERN_TYPES)


def _hash_nibbles(s: str, n: int) -> np.ndarray:
    """Turn a hex string into n float values in [0,1]."""
    h = hashlib.sha256(s.encode()).hexdigest()
    out = np.zeros(n, dtype=np.float32)
    for i in range(min(n, len(h))):
        out[i] = int(h[i], 16) / 15.0
    return out


def _build_pattern_embedding(patterns: list) -> np.ndarray:
    """
    Build (N, _EMBD_DIM) float32 embedding matrix.
    Row per pattern:
      [0]      occ_norm         — occurrence_count / max_occ
      [1:N_T]  type_onehot      — one-hot pattern_type
      [N_T:N_T+8]  ctx_nibbles  — context_hash signal
      [N_T+8:N_T+16] cnt_nibbles — content_hash signal
      [rest]   zeros
    """
    max_occ = max((p.get("occurrence_count", 1) for p in patterns), default=1)
    embd = np.zeros((_TOP_N_PATS, _EMBD_DIM), dtype=np.float32)
    for i, p in enumerate(patterns[:_TOP_N_PATS]):
        occ = p.get("occurrence_count", 1) / max(max_occ, 1)
        embd[i, 0] = occ
        t_idx = _TYPE_IDX.get(p.get("pattern_type", ""), 0)
        if t_idx < _N_TYPES:
            embd[i, 1 + t_idx] = 1.0
        off = 1 + _N_TYPES
        ctx_nib = _hash_nibbles(p.get("context_hash", ""), 8)
        embd[i, off:off+8] = ctx_nib
        cnt_nib = _hash_nibbles(p.get("content_hash", ""), 8)
        embd[i, off+8:off+16] = cnt_nib
    return embd


def _build_domain_block(domain: str, node: dict, all_patterns: list,
                         embd: np.ndarray) -> dict:
    """
    Build tensors for one domain block.
    attn_k  (_EMBD_DIM, _EMBD_DIM) — key projection from domain signal
    attn_v  (_EMBD_DIM, _EMBD_DIM) — value projection from pattern weights
    ffn_up  (_EMBD_DIM*4, _EMBD_DIM) — scratchpad gate
    ffn_dn  (_EMBD_DIM, _EMBD_DIM*4) — output collapse
    """
    gap    = float(node.get("composite", node.get("gap_probability", 0.8)))
    score  = 1.0 - gap  # domain strength
    grade_probe = node.get("probe_grade", "F")
    grade_argue = node.get("argue_grade", "F")
    grade_val   = {"A": 1.0, "B": 0.75, "C": 0.55, "D": 0.35, "F": 0.1}
    pv = grade_val.get(grade_probe, 0.1)
    av = grade_val.get(grade_argue, 0.1)

    # domain signal vector — seeded from gap, grades, domain hash
    d_seed = _hash_nibbles(domain, _EMBD_DIM)
    d_sig  = d_seed * score
    d_sig[0] = score
    d_sig[1] = pv
    d_sig[2] = av
    d_sig[3] = gap

    # attn_k: outer product of d_sig with itself → correlation kernel
    attn_k = np.outer(d_sig, d_sig).astype(np.float32)
    # normalize
    nrm = np.linalg.norm(attn_k) + 1e-8
    attn_k = (attn_k / nrm).astype(np.float32)

    # attn_v: value projection from pattern type distribution in this domain
    type_dist = np.zeros(_EMBD_DIM, dtype=np.float32)
    domain_pats = [p for p in all_patterns
                   if domain.lower() in str(p.get("metadata", {}).get("domain", "")).lower()
                   or domain.lower() in str(p.get("metadata", {}).get("primary_domain", "")).lower()]
    if domain_pats:
        for p in domain_pats[:500]:
            t_idx = _TYPE_IDX.get(p.get("pattern_type", ""), 0)
            occ = p.get("occurrence_count", 1)
            if t_idx < _EMBD_DIM:
                type_dist[t_idx] += occ
        type_dist /= (np.linalg.norm(type_dist) + 1e-8)
    else:
        type_dist = d_sig.copy()

    attn_v = np.outer(type_dist, d_sig).astype(np.float32)

    # ffn_up: scratchpad gate — random seeded from domain hash, scaled by score
    rng = np.random.default_rng(seed=int(hashlib.md5(domain.encode()).hexdigest()[:8], 16))
    ffn_up = rng.standard_normal((_EMBD_DIM * _FFN_MULT, _EMBD_DIM)).astype(np.float32)
    ffn_up *= score * 0.02  # small init, domain-gated

    ffn_dn = rng.standard_normal((_EMBD_DIM, _EMBD_DIM * _FFN_MULT)).astype(np.float32)
    ffn_dn *= score * 0.02

    return {"attn_k": attn_k, "attn_v": attn_v,
            "ffn_up": ffn_up, "ffn_dn": ffn_dn}


def _build_chain_embedding(spawn_log: list) -> np.ndarray:
    """
    (len(spawn_log), _EMBD_DIM) temporal chain matrix.
    Each row encodes one spawn event: pattern_count delta + type shift signal.
    """
    n = len(spawn_log)
    chain = np.zeros((n, _EMBD_DIM), dtype=np.float32)
    prev_count = 0
    for i, ev in enumerate(spawn_log):
        count = int(ev.get("pattern_count") or prev_count or 0)
        delta = (count - prev_count) / max(count, 1)
        chain[i, 0] = delta
        chain[i, 1] = count / max(spawn_log[-1].get("pattern_count", count), 1)
        ts_hash = _hash_nibbles(str(ev.get("ts", ev.get("timestamp", i))), 8)
        chain[i, 2:10] = ts_hash
        chain[i, 10] = i / max(n - 1, 1)  # position in chain
        prev_count = count
    return chain


def _load_bpe_tokenizer(tokenizer_dir: str):
    """
    Read tokenizer.json from a HF BPE model dir.
    Returns (tokens: list[str], scores: list[float], types: list[int], merges: list[str])
    with exactly _VOCAB_SIZE entries for tokens/scores/types.
    """
    tj = json.loads(Path(tokenizer_dir, "tokenizer.json").read_text())
    vocab   = tj["model"]["vocab"]          # {token_str: id}
    merges  = tj["model"].get("merges", []) # ["Ġ Ġ", ...]
    added   = {a["id"]: a["content"] for a in tj.get("added_tokens", [])}
    special = {a["id"] for a in tj.get("added_tokens", []) if a.get("special", False)}

    tokens = [""] * _VOCAB_SIZE
    scores = [0.0] * _VOCAB_SIZE
    types  = [1]   * _VOCAB_SIZE   # 1=NORMAL

    for tok, idx in vocab.items():
        if idx < _VOCAB_SIZE:
            tokens[idx] = tok
    for idx, content in added.items():
        if idx < _VOCAB_SIZE:
            tokens[idx] = content
            types[idx]  = 3  # CONTROL
    for idx in special:
        if idx < _VOCAB_SIZE:
            types[idx] = 3
    # fill any remaining empty slots with placeholder
    for i in range(_VOCAB_SIZE):
        if not tokens[i]:
            tokens[i] = f"[PAD_{i}]"
            types[i]  = 5  # UNUSED

    return tokens, scores, types, merges


def export_from_context(
        context_json: str,
        output_dir:   str,
        name:         str = "MorphOmega",
) -> str:
    """
    Read gguf_context_ready.json + gguf_tensors_ready.npz produced by
    gguf_context_translator.py and write a morph-omega GGUF.

    No synthetic tensors — everything comes from the translator's signal chain.
    """
    import gguf

    ctx_path = Path(context_json)
    ctx      = json.loads(ctx_path.read_text())
    arch_cfg = ctx["architecture"]
    temporal = ctx.get("temporal", {})
    dom_cfg  = ctx.get("domain_configs", {})

    # Locate npz and namemap alongside the context JSON
    npz_path     = ctx_path.parent / "gguf_tensors_ready.npz"
    namemap_path = ctx_path.parent / "gguf_tensor_namemap.json"
    namemap      = json.loads(namemap_path.read_text())   # npz_key → tensor_name
    npz          = np.load(str(npz_path))

    # Recover tensors keyed by original llama-style name
    tensors: dict[str, np.ndarray] = {}
    for npz_key, tensor_name in namemap.items():
        if npz_key in npz:
            tensors[tensor_name] = npz[npz_key].astype(np.float32)

    out_dir  = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{name}_{ts}.gguf"

    n_domains = int(arch_cfg["n_layers"])
    embd_dim  = int(arch_cfg["embd_dim"])
    ffn_dim   = int(arch_cfg["ffn_dim"])
    n_heads   = int(arch_cfg["n_heads"])
    vocab_sz  = int(arch_cfg["vocab_size"])
    rope_theta = float(arch_cfg["rope_theta"])
    rms_eps    = float(arch_cfg["rms_eps"])

    domains = [d for d in dom_cfg.keys()]

    print(f"\n  MORPH-OMEGA CONTEXT → GGUF  [from translator]")
    print(f"  Context  : {ctx_path.name}")
    print(f"  Tensors  : {len(tensors)} loaded from npz")
    print(f"  Output   : {out_path.name}")
    print(f"  ROPE_THETA={rope_theta:.1f}  RMS_EPS={rms_eps:.2e}  N_HEADS={n_heads}")

    writer = gguf.GGUFWriter(str(out_path), "morph-omega")

    # ── General metadata ──────────────────────────────────────────────────
    writer.add_name(f"{name}-{ts}")
    writer.add_description(
        f"MorphOmega signal brain — {len(tensors)} tensors / "
        f"temporal_sha={temporal.get('temporal_sha','?')} / "
        f"patterns_sha={temporal.get('patterns_sha','?')}"
    )
    writer.add_author("gguf_context_translator/morph-omega")

    # ── Architecture KV ───────────────────────────────────────────────────
    writer.add_block_count(n_domains)
    writer.add_embedding_length(embd_dim)
    writer.add_feed_forward_length(ffn_dim)
    writer.add_head_count(n_heads)
    writer.add_head_count_kv(int(arch_cfg.get("n_kv_heads", n_heads)))
    writer.add_context_length(512)
    writer.add_vocab_size(vocab_sz)
    writer.add_rope_freq_base(rope_theta)
    writer.add_layer_norm_rms_eps(rms_eps)
    writer.add_key_length(embd_dim // n_heads)
    writer.add_value_length(embd_dim // n_heads)

    # ── Morph metadata ────────────────────────────────────────────────────
    writer.add_string("morph.temporal_sha",   temporal.get("temporal_sha", ""))
    writer.add_string("morph.patterns_sha",   temporal.get("patterns_sha", ""))
    writer.add_string("morph.domains",        ",".join(domains))
    writer.add_string("morph.domain_count",   str(n_domains))
    writer.add_string("morph.generated",      ts)
    nl_chain = temporal.get("nl_sha_chain", [])
    writer.add_string("morph.nl_sha_chain",   "|".join(nl_chain[:8]))
    kv_w = temporal.get("kv_weights", {})
    writer.add_string("morph.kv_weights",     json.dumps(kv_w))

    # Domain configs: probe/argue grade + gate factor per block
    for dom, dcfg in dom_cfg.items():
        pfx = f"morph.domain.{dom.lower().replace(' ','_')}"
        writer.add_string(f"{pfx}.probe",  dcfg.get("probe_grade", "?"))
        writer.add_string(f"{pfx}.argue",  dcfg.get("argue_grade", "?"))
        writer.add_float32(f"{pfx}.gate",  float(dcfg.get("gate_factor", 0.0)))
        writer.add_float32(f"{pfx}.gap",   float(dcfg.get("gap", 0.5)))

    # ── Tensors ───────────────────────────────────────────────────────────
    # Write global tensors first
    for name_t in ("token_embd.weight", "output_norm.weight",
                   "output.weight", "morph.chain.weight",
                   "morph-omega.domain_gaps"):
        if name_t in tensors:
            writer.add_tensor(name_t, tensors[name_t])

    # Per-block tensors in block order
    for i in range(n_domains):
        for suffix in ("attn_norm.weight", "attn_q.weight",
                       "attn_k.weight",    "attn_v.weight",
                       "attn_output.weight",
                       "ffn_norm.weight",  "ffn_gate.weight",
                       "ffn_up.weight",    "ffn_down.weight"):
            t_name = f"blk.{i}.{suffix}"
            if t_name in tensors:
                writer.add_tensor(t_name, tensors[t_name])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / 1024 / 1024
    written = sum(1 for n in tensors if n.startswith("blk.") or n in
                  ("token_embd.weight","output_norm.weight","output.weight",
                   "morph.chain.weight","morph-omega.domain_gaps"))
    print(f"\n  GGUF written  : {out_path}")
    print(f"  File size     : {size_mb:.1f} MB")
    print(f"  Arch          : morph-omega")
    print(f"  Tensors       : {written}")
    print(f"  Domains       : {', '.join(domains)}")
    return str(out_path)


def export_pattern_chain_to_gguf(
        pattern_db_path: str,
        morph_array_path: str,
        spawn_log_path: str,
        output_dir: str,
        name: str = "MorphOmega",
        tokenizer_dir: str = "",
) -> str:
    """
    Convert the omega pattern brain temporal chain → GGUF.
    No PyTorch or GPU required. Uses gguf.GGUFWriter directly.
    """
    import gguf

    db_path  = Path(pattern_db_path)
    ma_path  = Path(morph_array_path)
    sl_path  = Path(spawn_log_path)
    out_dir  = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"{name}_{ts}.gguf"

    print(f"\n  MORPH-OMEGA PATTERN BRAIN → GGUF")
    print(f"  Pattern DB   : {db_path}")
    print(f"  Morph array  : {ma_path}")
    print(f"  Spawn chain  : {sl_path}")
    print(f"  Output       : {out_path}")

    # ── Load sources ──────────────────────────────────────────────────────────
    print("\n  Loading pattern DB...", end=" ", flush=True)
    raw_db   = json.loads(db_path.read_text())
    patterns = list(raw_db.values())
    patterns.sort(key=lambda p: p.get("occurrence_count", 0), reverse=True)
    print(f"{len(patterns):,} patterns")

    print("  Loading morph array...", end=" ", flush=True)
    ma_state = json.loads(ma_path.read_text())
    nodes    = ma_state.get("nodes", {})
    # spawn_array.json uses entities+spawn_manifest instead of nodes — build nodes from it
    if not nodes:
        entities       = ma_state.get("entities", {})
        spawn_manifest = ma_state.get("spawn_manifest", {})
        for dom, names in spawn_manifest.items():
            dom_ents = [entities[n] for n in names if n in entities]
            if dom_ents:
                avg_w = sum(e.get("weight", 0.5) for e in dom_ents) / len(dom_ents)
                nodes[dom] = {
                    "composite":    round(1.0 - avg_w, 4),
                    "probe_grade":  "B",
                    "argue_grade":  "B",
                }
    domains  = list(nodes.keys())[:_N_DOMAINS]
    print(f"{len(domains)} domains: {', '.join(domains)}")

    print("  Loading spawn chain...", end=" ", flush=True)
    spawn_log = [json.loads(l) for l in sl_path.read_text().splitlines() if l.strip()]
    print(f"{len(spawn_log)} events")

    # ── Compute DB SHA for audit chain ────────────────────────────────────────
    db_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()[:16]
    print(f"  DB SHA       : {db_sha}")

    # ── Build tensors ─────────────────────────────────────────────────────────
    print("\n  Building tensors...")

    print(f"    token.embd.weight ({_TOP_N_PATS}×{_EMBD_DIM})...", end=" ", flush=True)
    token_embd = _build_pattern_embedding(patterns)
    print(f"{token_embd.nbytes // 1024}KB")

    print(f"    morph.chain.weight ({len(spawn_log)}×{_EMBD_DIM})...", end=" ", flush=True)
    chain_embd = _build_chain_embedding(spawn_log)
    print(f"{chain_embd.nbytes // 1024}KB")

    domain_blocks = {}
    total_block_bytes = 0
    for i, domain in enumerate(domains):
        node = nodes[domain]
        blk  = _build_domain_block(domain, node, patterns, token_embd)
        domain_blocks[i] = (domain, blk)
        blk_bytes = sum(t.nbytes for t in blk.values())
        total_block_bytes += blk_bytes
        print(f"    blk.{i} [{domain:<20}] gap={node.get('composite', 0.8):.2f} "
              f"  {blk_bytes//1024}KB")

    # output.weight: (N_DOMAINS, _EMBD_DIM) — domain output projection
    out_weight = np.zeros((_N_DOMAINS, _EMBD_DIM), dtype=np.float32)
    for i, domain in enumerate(domains):
        node = nodes[domain]
        gap  = float(node.get("composite", 0.8))
        out_weight[i] = _hash_nibbles(domain, _EMBD_DIM) * (1.0 - gap)
    out_weight[out_weight < 0] = 0  # rectify

    total_bytes = token_embd.nbytes + chain_embd.nbytes + total_block_bytes + out_weight.nbytes
    print(f"\n  Total tensor data : {total_bytes / 1024 / 1024:.1f} MB")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    tok_tokens, tok_scores, tok_types, tok_merges = [], [], [], []
    if tokenizer_dir and Path(tokenizer_dir, "tokenizer.json").exists():
        print(f"\n  Loading tokenizer from {tokenizer_dir} ...", end=" ", flush=True)
        tok_tokens, tok_scores, tok_types, tok_merges = _load_bpe_tokenizer(tokenizer_dir)
        print(f"{len(tok_tokens):,} tokens, {len(tok_merges):,} merges")
    else:
        print("\n  [WARN] No tokenizer_dir — output will lack tokenizer metadata")

    # ── Expand token embedding to full vocab ──────────────────────────────────
    # morph pattern embeddings fill first _TOP_N_PATS rows; rest small-random
    full_vocab = _VOCAB_SIZE if tok_tokens else _TOP_N_PATS
    rng_embd = np.random.default_rng(seed=0x4D4F5246)
    token_embd_full = rng_embd.standard_normal((full_vocab, _EMBD_DIM)).astype(np.float32) * 0.01
    token_embd_full[:_TOP_N_PATS] = token_embd   # plant morph patterns at start
    # output weight = tied embeddings
    out_weight_full = token_embd_full.copy()

    # ── Write GGUF (qwen2-compatible) ─────────────────────────────────────────
    print(f"\n  Writing GGUF → {out_path.name}  [arch=qwen2]")
    writer = gguf.GGUFWriter(str(out_path), "qwen2")

    # ── General metadata ──────────────────────────────────────────────────────
    writer.add_name(f"{name}-{ts}")
    writer.add_description(
        f"MorphOmega pattern brain (qwen2-compat) — {len(patterns):,} patterns / "
        f"{len(spawn_log)} chain events / DB SHA {db_sha}"
    )
    writer.add_author("omega-v48/pattern-brain")

    # ── qwen2 architecture KV ─────────────────────────────────────────────────
    writer.add_block_count(_N_DOMAINS)
    writer.add_embedding_length(_EMBD_DIM)
    writer.add_feed_forward_length(_EMBD_DIM * _FFN_MULT)
    writer.add_head_count(_N_HEADS)
    writer.add_head_count_kv(_N_KV_HEADS)
    writer.add_context_length(512)
    writer.add_vocab_size(full_vocab)
    writer.add_rope_freq_base(_ROPE_THETA)
    writer.add_layer_norm_rms_eps(_RMS_EPS)
    writer.add_key_length(_EMBD_DIM // _N_HEADS)
    writer.add_value_length(_EMBD_DIM // _N_HEADS)

    # preserve morph metadata as custom strings
    writer.add_string("morph.pattern_count",  str(len(patterns)))
    writer.add_string("morph.pattern_types",  str(len(_PATTERN_TYPES)))
    writer.add_string("morph.domain_count",   str(len(domains)))
    writer.add_string("morph.chain_depth",    str(len(spawn_log)))
    writer.add_string("morph.db_sha",         db_sha)
    writer.add_string("morph.domains",        ",".join(domains))
    writer.add_string("morph.generated",      ts)

    # ── Tokenizer KV ──────────────────────────────────────────────────────────
    if tok_tokens:
        writer.add_string("tokenizer.ggml.model", "gpt2")
        writer.add_array("tokenizer.ggml.tokens",     tok_tokens)
        writer.add_array("tokenizer.ggml.scores",     tok_scores)
        writer.add_array("tokenizer.ggml.token_type", tok_types)
        if tok_merges:
            writer.add_array("tokenizer.ggml.merges", tok_merges)
        writer.add_uint32("tokenizer.ggml.bos_token_id",     _BOS_ID)
        writer.add_uint32("tokenizer.ggml.eos_token_id",     _EOS_ID)
        writer.add_uint32("tokenizer.ggml.padding_token_id", _PAD_ID)
        # read chat template from tokenizer_config if present
        tc_path = Path(tokenizer_dir, "tokenizer_config.json")
        if tc_path.exists():
            tc = json.loads(tc_path.read_text(encoding="utf-8-sig"))
            tmpl = tc.get("chat_template", "")
            if tmpl:
                writer.add_string("tokenizer.chat_template", tmpl)

    # ── Tensors ───────────────────────────────────────────────────────────────
    ones  = np.ones(_EMBD_DIM, dtype=np.float32)
    zeros = np.zeros(_EMBD_DIM, dtype=np.float32)
    rng   = np.random.default_rng(seed=0x4D4F5246)

    writer.add_tensor("token_embd.weight", token_embd_full)
    writer.add_tensor("output_norm.weight", ones.copy())
    writer.add_tensor("output.weight", out_weight_full)

    for i, (domain, blk) in domain_blocks.items():
        d_rng = np.random.default_rng(
            seed=int(hashlib.md5(domain.encode()).hexdigest()[:8], 16))

        # norm weights — ones (RMSNorm identity)
        writer.add_tensor(f"blk.{i}.attn_norm.weight", ones.copy())
        writer.add_tensor(f"blk.{i}.ffn_norm.weight",  ones.copy())

        # QKV — attn_q synthetic (small identity-scaled), k/v from morph
        attn_q = d_rng.standard_normal((_EMBD_DIM, _EMBD_DIM)).astype(np.float32) * 0.02
        writer.add_tensor(f"blk.{i}.attn_q.weight",      attn_q)
        writer.add_tensor(f"blk.{i}.attn_k.weight",      blk["attn_k"])
        writer.add_tensor(f"blk.{i}.attn_v.weight",      blk["attn_v"])

        # QKV biases — zeros (Qwen2 expects them)
        writer.add_tensor(f"blk.{i}.attn_q_bias", zeros.copy())
        writer.add_tensor(f"blk.{i}.attn_k_bias", zeros.copy())
        writer.add_tensor(f"blk.{i}.attn_v_bias", zeros.copy())

        # output projection — transpose of attn_v as a cheap init
        attn_out = blk["attn_v"].T.copy()
        writer.add_tensor(f"blk.{i}.attn_output.weight", attn_out)

        # FFN — gate=copy of ffn_up (SwiGLU), up/down from morph
        writer.add_tensor(f"blk.{i}.ffn_gate.weight", blk["ffn_up"].copy())
        writer.add_tensor(f"blk.{i}.ffn_up.weight",   blk["ffn_up"])
        writer.add_tensor(f"blk.{i}.ffn_down.weight", blk["ffn_dn"])  # renamed

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    n_tensors = 3 + _N_DOMAINS * 11  # norm×2 + q/k/v + qkv_bias×3 + out + gate/up/down
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"\n  GGUF written  : {out_path}")
    print(f"  File size     : {size_mb:.1f} MB")
    print(f"  Arch          : qwen2 (llama.cpp compatible)")
    print(f"  Tensors       : {n_tensors} total")
    print(f"  Vocab         : {full_vocab:,} tokens")
    print(f"  Chain depth   : {len(spawn_log)} spawn events")
    print(f"  DB SHA        : {db_sha}")
    return str(out_path)


# ─────────────────────────────────────────────────────────────────────────────
# Morph-taxonomy GGUF export
# Architecture: morph-taxonomy
#   token.embd.weight     [V, 128]  BOW token embeddings
#   morph.proj.weight     [D, 128]  projection from embed to HD space
#   morph.attn.q.weight   [D, D]    query projection (identity init)
#   morph.attn.node.weight [D, D]   node projection
#   morph.attn.out.weight  [D, D]   output projection
#   morph.taxonomy.hvs    [N, D]    node hypervectors
#   morph.taxonomy.attn_w [N, 7]    per-node axis weights (6w1h)
# ─────────────────────────────────────────────────────────────────────────────

def prepare_taxonomy_context(
    encoder_pt: Path,
    node_hvs_pt: Path,
    attn_tensors_json: Path,
    output_dir: Path,
    name: str = "MorphTaxonomy",
    n_hops: int = 4,
) -> dict:
    """
    Load encoder_best.pt + node_hvs.pt + attn_tensors.json and build
    the tensor dict needed for morph-taxonomy GGUF export.

    Returns a dict: {"tensors": {...}, "meta": {...}}
    """
    import torch
    import torch.nn.functional as F

    # Load encoder checkpoint
    ckpt = torch.load(encoder_pt, map_location="cpu", weights_only=False)
    enc_state = ckpt.get("encoder", ckpt)
    vocab     = ckpt.get("vocab", {})
    V         = enc_state["embed.weight"].shape[0]
    embed_dim = enc_state["embed.weight"].shape[1]

    token_embd = enc_state["embed.weight"].numpy()     # [V, 128]
    morph_proj = enc_state["proj.weight"].numpy()      # [D, 128]

    # Load node hypervectors
    from torchhd.tensors.map import MAPTensor
    torch.serialization.add_safe_globals([MAPTensor])
    hvs = torch.load(node_hvs_pt, map_location="cpu", weights_only=True)
    if hasattr(hvs, "float"):
        hvs = hvs.float()
    hvs = F.normalize(hvs, dim=-1)   # [N, D]
    N, D = hvs.shape

    # Load attn_tensors
    with open(attn_tensors_json) as f:
        attn_raw = json.load(f)

    # Build attn_w matrix [N, 7] in node_id order
    # attn_raw is a dict: node_id → {"weights": [7 floats], ...}
    # We need node order — load node_ids from baseline_v001 or build
    node_ids_path = node_hvs_pt.parent / "node_ids.json"
    if not node_ids_path.exists():
        node_ids_path = Path(__file__).resolve().parents[2] / "main" / "dist" / "baseline_v001" / "node_ids.json"

    with open(node_ids_path) as f:
        node_ids = json.load(f)

    attn_w = np.zeros((N, 7), dtype=np.float32)
    AXES = ["WHAT", "WHEN", "WHERE", "HOW", "WHY", "WHO", "WHICH"]
    for i, nid in enumerate(node_ids):
        entry = attn_raw.get(nid, [1/7]*7)
        if isinstance(entry, dict):
            weights = entry.get("weights", [1/7]*7)
        else:
            weights = entry
        if len(weights) < 7:
            weights = [1/7]*7
        attn_w[i] = np.array(weights[:7], dtype=np.float32)

    # NOTE: identity attention projections are omitted — they will be reconstructed
    # at inference time. The routing is done via hvs cosine similarity only.

    tensors = {
        "token.embd.weight":     token_embd.astype(np.float32),
        "morph.proj.weight":     morph_proj.astype(np.float32),
        "morph.taxonomy.hvs":    hvs.numpy().astype(np.float32),
        "morph.taxonomy.attn_w": attn_w,
    }

    meta = {
        "arch":         "morph-taxonomy",
        "name":         name,
        "n_nodes":      N,
        "D":            D,
        "vocab_size":   V,
        "embed_dim":    embed_dim,
        "n_axes":       7,
        "axes":         ",".join(AXES),
        "n_hops":       n_hops,
        "node_ids":     ",".join(node_ids[:32]) + (f"...({N} total)" if N > 32 else ""),
        "generated":    datetime.datetime.utcnow().isoformat() + "Z",
    }
    return {"tensors": tensors, "meta": meta, "vocab": vocab, "node_ids": node_ids}


def export_taxonomy_to_gguf(
    encoder_pt: Path = None,
    node_hvs_pt: Path = None,
    attn_tensors_json: Path = None,
    output_dir: Path = None,
    name: str = "MorphTaxonomy",
    n_hops: int = 4,
) -> str:
    """
    Export morph-taxonomy arch to GGUF.
    Output: <output_dir>/morph_v002.gguf
    """
    from gguf import GGUFWriter, GGMLQuantizationType

    ROOT_GGUF = Path(__file__).resolve().parents[2]
    DIST      = ROOT_GGUF / "main" / "dist"

    if encoder_pt is None:
        encoder_pt = DIST / "training_checkpoints" / "encoder_best.pt"
    if node_hvs_pt is None:
        node_hvs_pt = DIST / "baseline_v001" / "node_hvs.pt"
    if attn_tensors_json is None:
        attn_tensors_json = ROOT_GGUF / "main" / "build" / "attn_tensors.json"
    if output_dir is None:
        output_dir = DIST / "build_v002"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "morph_v002.gguf"

    print(f"  Preparing morph-taxonomy tensors...")
    ctx = prepare_taxonomy_context(
        encoder_pt, node_hvs_pt, attn_tensors_json, output_dir, name, n_hops
    )
    tensors  = ctx["tensors"]
    meta     = ctx["meta"]

    print(f"  Writing GGUF: {out_path}")
    writer = GGUFWriter(str(out_path), arch="morph-taxonomy")

    # Metadata
    writer.add_uint32("morph.taxonomy.n_nodes",   meta["n_nodes"])
    writer.add_uint32("morph.taxonomy.dim",        meta["D"])
    writer.add_uint32("morph.taxonomy.n_axes",     meta["n_axes"])
    writer.add_uint32("morph.taxonomy.n_hops",     meta["n_hops"])
    writer.add_uint32("morph.embedding.length",    meta["embed_dim"])
    writer.add_uint32("morph.context_length",      512)
    writer.add_string("morph.taxonomy.axes",       meta["axes"])
    writer.add_string("morph.taxonomy.node_ids",   meta["node_ids"])
    writer.add_string("morph.generated",           meta["generated"])
    writer.add_string("morph.name",                meta["name"])
    writer.add_uint32("morph.vocab_size",          meta["vocab_size"])

    # Tensors
    for tname, tdata in tensors.items():
        writer.add_tensor(tname, tdata)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  ✓ morph-taxonomy GGUF: {out_path}")
    print(f"    arch=morph-taxonomy  N={meta['n_nodes']}  D={meta['D']}")
    print(f"    vocab={meta['vocab_size']}  axes=7  hops={meta['n_hops']}")
    print(f"    size: {size_mb:.1f} MB")

    # --- companion sidecar files (HF-compatible) ----------------------------
    _write_morph_sidecars(output_dir, ctx)
    return str(out_path)


def _write_morph_sidecars(output_dir: Path, ctx: dict) -> None:
    """Write tokenizer_config.json, tokenizer.json and config.json alongside GGUF.

    These let HF AutoTokenizer and infer.py locate model metadata without
    reading GGUF KV fields.  The tokenizer replicates the exact normalization
    used at training: re.findall(r'[a-z0-9]+', text.lower()).
    """
    import json as _json, datetime

    meta  = ctx["meta"]
    vocab = ctx["vocab"]          # {token: int}
    vocab_size = meta["vocab_size"]
    D          = meta["D"]
    embed_dim  = meta["embed_dim"]
    n_nodes    = meta["n_nodes"]
    axes_str   = meta["axes"]

    # --- tokenizer_config.json ----------------------------------------------
    tok_cfg = {
        "model_type":        "morph",
        "tokenizer_class":   "PreTrainedTokenizerFast",
        "bos_token":         "<s>",
        "eos_token":         "</s>",
        "unk_token":         "<unk>",
        "normalizer":        "lowercase_alnum",
        "added_tokens_decoder": {
            "0": {"content": "<unk>", "special": True},
            "1": {"content": "<s>",   "special": True},
            "2": {"content": "</s>",  "special": True},
        },
    }
    (output_dir / "tokenizer_config.json").write_text(
        _json.dumps(tok_cfg, indent=2), encoding="utf-8"
    )

    # --- tokenizer.json (HF WordLevel format) --------------------------------
    # Sort vocab by id for deterministic order
    sorted_vocab = dict(sorted(vocab.items(), key=lambda x: x[1]))
    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "special": True},
            {"id": 1, "content": "<s>",   "single_word": False, "lstrip": False, "rstrip": False, "special": True},
            {"id": 2, "content": "</s>",  "single_word": False, "lstrip": False, "rstrip": False, "special": True},
        ],
        "normalizer": {"type": "Lowercase"},
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "[a-z0-9]+"}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": {"type": "WordLevel"},
        "model": {
            "type": "WordLevel",
            "vocab": sorted_vocab,
            "unk_token": "<unk>",
        },
    }
    (output_dir / "tokenizer.json").write_text(
        _json.dumps(tokenizer_json, indent=2), encoding="utf-8"
    )

    # --- config.json ---------------------------------------------------------
    config = {
        "architectures":    ["MorphTaxonomy"],
        "model_type":       "morph",
        "arch":             "morph-taxonomy",
        "vocab_size":       vocab_size,
        "hidden_size":      embed_dim,
        "hd_dim":           D,
        "n_nodes":          n_nodes,
        "n_axes":           7,
        "axes":             axes_str,
        "n_hops":           meta["n_hops"],
        "bos_token_id":     1,
        "eos_token_id":     2,
        "generated_at":     datetime.datetime.utcnow().isoformat() + "Z",
    }
    (output_dir / "config.json").write_text(
        _json.dumps(config, indent=2), encoding="utf-8"
    )
    print(f"  ✓ sidecars written: config.json  tokenizer.json  tokenizer_config.json")


# ─────────────────────────────────────────────────────────────────────────────
# Original: PyTorch base model → GGUF (Unsloth path)
# ─────────────────────────────────────────────────────────────────────────────

def export_base_to_gguf(base_model_path: str, output_dir: str,
                        quantization_method: str = "q4_k_m") -> str:
    print(f"Export base to GGUF\n - Base: {base_model_path}\n - Quant: {quantization_method}")
    try:
        import torch
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model_path, load_in_4bit=False,
            torch_dtype=torch.float16,
        )
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name  = Path(base_model_path).name
        gguf_path  = out_dir / f"{base_name}.{quantization_method}.gguf"
        print(f"Saving GGUF: {gguf_path}")
        model.save_pretrained_gguf(str(gguf_path), tokenizer,
                                   quantization_method=quantization_method)
        print("Export complete")
        return str(gguf_path)
    except Exception as e:
        print(f"Export failed: {e}")
        import traceback; traceback.print_exc()
        return ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Export model or pattern chain to GGUF."
    )
    p.add_argument("--base",   default=None,
                   help="Path to HF base model (PyTorch path, omit for pattern-chain mode)")
    p.add_argument("--output", default=str(Path(__file__).parent.parent / "exports" / "gguf"),
                   help="Output directory")
    p.add_argument("--quant",  default="q4_k_m")
    p.add_argument("--from-pattern-chain", action="store_true",
                   help="Build GGUF from omega pattern brain (no base model needed)")
    p.add_argument("--pattern-db",
                   default=str(Path(__file__).parent.parent / "pymanifest_patterns.json"))
    p.add_argument("--morph-array",
                   default=str(Path(__file__).parent.parent / "variants" / "morph_array_state.json"))
    # Auto-find latest brain_map as spawn log fallback (brain_maps live in pymanifest/variants/)
    _variants_dir = Path(__file__).parent.parent.parent / "variants"
    _brain_maps   = sorted(_variants_dir.glob("brain_map_*.jsonl"), key=lambda p: p.stat().st_mtime)
    _default_spawn_log = str(_brain_maps[-1]) if _brain_maps else str(_variants_dir / "spawn_log.jsonl")
    p.add_argument("--spawn-log", default=_default_spawn_log)
    p.add_argument("--name", default="MorphOmega")
    p.add_argument("--from-context", default=None,
                   help="Path to gguf_context_ready.json (translator output)")
    p.add_argument("--tokenizer-dir",
                   default="/home/commander/Trainer/Models/Morph0.1-10m-Babble",
                   help="HF model dir with tokenizer.json (for qwen2-compat GGUF)")
    p.add_argument("--taxonomy", action="store_true",
                   help="Export morph-taxonomy arch GGUF (default if no --base given and no --from-pattern-chain)")
    p.add_argument("--encoder-pt", default=None, help="Path to encoder_best.pt for --taxonomy mode")
    p.add_argument("--node-hvs-pt", default=None, help="Path to node_hvs.pt for --taxonomy mode")
    p.add_argument("--attn-tensors", default=None, help="Path to attn_tensors.json for --taxonomy mode")
    p.add_argument("--n-hops", type=int, default=4, help="Number of CoT hops for --taxonomy mode (default: 4)")
    args = p.parse_args()

    if args.from_context:
        out = export_from_context(
            context_json = args.from_context,
            output_dir   = args.output,
            name         = args.name,
        )
    elif args.taxonomy:
        from pathlib import Path as P
        out = export_taxonomy_to_gguf(
            encoder_pt        = P(args.encoder_pt) if args.encoder_pt else None,
            node_hvs_pt       = P(args.node_hvs_pt) if args.node_hvs_pt else None,
            attn_tensors_json = P(args.attn_tensors) if args.attn_tensors else None,
            output_dir        = P(args.output),
            name              = args.name,
            n_hops            = args.n_hops,
        )
    elif args.from_pattern_chain or args.base is None:
        out = export_pattern_chain_to_gguf(
            pattern_db_path=args.pattern_db,
            morph_array_path=args.morph_array,
            spawn_log_path=args.spawn_log,
            output_dir=args.output,
            name=args.name,
            tokenizer_dir=args.tokenizer_dir,
        )
    else:
        out = export_base_to_gguf(args.base, args.output, args.quant)

    if not out:
        sys.exit(2)
    print(f"\nGGUF_PATH: {out}")
