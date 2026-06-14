#!/usr/bin/env python3
"""
gguf_context_translator.py  —  Prepares all context sources for GGUF export.

Reads bottom-up from token signals through KV space to produce a complete,
llama.cpp-compatible tensor context package. The exporter then just writes.

Signal chain (bottom-up):
  token (pattern occurrence_count + type)
    → cam_sig8 (from gguf_tensor_cluster in scratch_pad)
      → attn_norm  (RMS weights from cam entropy × domain std)
      → attn_q     (query: cam rotation of attn_k)
      → attn_output (output proj: nl_sha seeded outer products)
      → ffn_norm   (gap-gated norm weights)
      → ffn_gate   (hook_score gated SwiGLU gate)
    → COLLAPSE_CANDIDATE hook_scores → gate magnitude per domain
    → MORPH_ARRAY gap_probability   → tensor scaling / norm
    → thought_chain nl_sha          → temporal checksum chain
    → temporal_alpha kv_weights     → domain confidence priors

Sources:
  scratch_pad.json          (gguf_tensor_cluster, COLLAPSE_CANDIDATE, MORPH_ARRAY,
                             thought_chain, gguf_baseline_anchor, weight_mix)
  morph_array_state.json    (probe_grade, argue_grade per domain)
  pymanifest_patterns.json  (top patterns for token_embd)
  brain_definition_bridge.json (domain→block mapping, gap priors, brain compartments)
  spawn_log.jsonl            (temporal chain for ROPE_THETA derivation)
  temporal_alpha_registry.json (if exists: SHA, kv_weights, domain_regex)

Outputs:
  variants/gguf_context_ready.json   — architecture, temporal, domain metadata
  variants/gguf_tensors_ready.npz    — all pre-computed tensors, keyed by llama name

Usage:
  python3 gguf_context_translator.py [--out DIR] [--dry-run] [--json]
  python3 gguf_context_translator.py --verify   (check output files)
"""
import re
import os
import sys
import json
import math
import hashlib
import argparse
import datetime
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

# ── Paths ──────────────────────────────────────────────────────────────────
_HERE        = Path(__file__).parent
_SCRATCH     = _HERE / "variants" / "scratch_pad.json"
_ARRAY_STATE = _HERE / "variants" / "morph_array_state.json"
_PATTERNS    = _HERE / "pymanifest_patterns.json"
_BRIDGE      = _HERE / "variants" / "morph_gguf" / "brain_definition_bridge.json"
_SPAWN_LOG   = _HERE / "variants" / "spawn_log.jsonl"
_TA_REG      = _HERE / "variants" / "temporal_alpha_registry.json"
_OUT_DIR     = _HERE / "variants"

# ── Architecture constants (morph-omega) ──────────────────────────────────
_EMBD_DIM    = 64
_N_DOMAINS   = 10
_FFN_MULT    = 4
_FFN_DIM     = _EMBD_DIM * _FFN_MULT      # 256
_N_HEADS     = 8                            # 64 / 8
_N_KV_HEADS  = 8
_HEAD_DIM    = _EMBD_DIM // _N_HEADS       # 8
_TOP_N_PATS  = 10_000
_RMS_EPS_DEFAULT = 1e-5
_ROPE_THETA_DEFAULT = 10_000.0
_BOS_ID, _EOS_ID, _PAD_ID = 1, 2, 0

_GRADE_FLOAT = {"A+": 1.0, "A": 0.88, "B": 0.75, "C": 0.60, "D": 0.40, "F": 0.15}

_DOMAIN_ORDER = [
    "Physics", "Chemistry", "Biology", "Mathematics",
    "Computer Science", "Astronomy", "Literature",
    "Philosophy", "History", "Economics",
]

# Original GGUF has 24 blocks — map evenly to 10 morph domains
# blk.0-23 from Morph0.1-10m → assign 2-3 source blocks per morph domain
_BLOCK_TO_DOMAIN_MAP: Dict[int, str] = {}
for _i, _d in enumerate(_DOMAIN_ORDER):
    for _b in range(
        round(_i * 24 / _N_DOMAINS),
        round((_i + 1) * 24 / _N_DOMAINS)
    ):
        _BLOCK_TO_DOMAIN_MAP[_b] = _d


# ═══════════════════════════════════════════════════════════════════════════
# Source loaders
# ═══════════════════════════════════════════════════════════════════════════

def _load_scratch() -> Dict[str, List]:
    if not _SCRATCH.exists():
        return {}
    raw = json.loads(_SCRATCH.read_text())
    return raw if isinstance(raw, dict) else {}


def _load_array_state() -> Dict:
    if not _ARRAY_STATE.exists():
        return {}
    return json.loads(_ARRAY_STATE.read_text())


def _load_bridge() -> Dict:
    if not _BRIDGE.exists():
        return {}
    return json.loads(_BRIDGE.read_text())


def _load_spawn_log() -> List[Dict]:
    if not _SPAWN_LOG.exists():
        return []
    lines = []
    for line in _SPAWN_LOG.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                lines.append(json.loads(line))
            except Exception:
                pass
    return lines


def _load_ta_registry() -> Dict:
    if not _TA_REG.exists():
        return {}
    try:
        return json.loads(_TA_REG.read_text())
    except Exception:
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# Scratch-pad signal extractors
# ═══════════════════════════════════════════════════════════════════════════

def _extract_tensor_clusters(scratch: Dict) -> Dict[str, List[Dict]]:
    """
    Index gguf_tensor_cluster entries by domain (via block_idx → domain map).
    Returns {domain: [cluster_entry, ...]}
    """
    by_domain: Dict[str, List] = defaultdict(list)
    for entries in scratch.values():
        if not isinstance(entries, list):
            continue
        for e in entries:
            if not isinstance(e, dict):
                continue
            if e.get("type") != "gguf_tensor_cluster":
                continue
            meta = e.get("meta", {})
            blk  = meta.get("block_idx")
            if blk is None:
                # Try parsing from content: "blk.N.tensor_name | ..."
                m = re.match(r"blk\.(\d+)\.", e.get("content", ""))
                if m:
                    blk = int(m.group(1))
            if blk is not None:
                domain = _BLOCK_TO_DOMAIN_MAP.get(int(blk), "")
                if domain:
                    by_domain[domain].append({
                        "blk":       blk,
                        "cam_sig8":  meta.get("cam_sig8", [1.0] * 8),
                        "entropy":   float(meta.get("entropy", 2.0)),
                        "std":       _parse_std(e.get("content", "")),
                        "n_params":  meta.get("n_params", 0),
                        "tensor_group": meta.get("tensor_group", ""),
                        "weight":    float(e.get("weight", 0.1)),
                    })
    return dict(by_domain)


def _parse_std(content: str) -> float:
    m = re.search(r"std=([\d.]+)", content)
    return float(m.group(1)) if m else 0.1


def _extract_collapse_candidates(scratch: Dict) -> Dict[str, Dict]:
    """
    Per-domain: aggregate hook_scores from COLLAPSE_CANDIDATE entries.
    Returns {domain: {factual, semantic, gap, weight}}
    """
    by_domain: Dict[str, Dict] = {}
    for dom in _DOMAIN_ORDER:
        entries = [e for e in scratch.get(dom.lower(), [])
                   + scratch.get(dom, [])
                   if isinstance(e, dict) and e.get("type") == "COLLAPSE_CANDIDATE"]
        if not entries:
            by_domain[dom] = {"factual": 0.2, "semantic": 0.1, "gap": 0.5, "weight": 0.1}
            continue
        factuals  = []
        semantics = []
        gaps      = []
        weights   = []
        for e in entries:
            meta = e.get("meta", {})
            chain = meta.get("_chain", {})
            hs    = chain.get("hook_scores", {})
            factuals.append(float(hs.get("Factual_Accuracy", 0.1)))
            semantics.append(float(hs.get("Semantic_Accuracy", 0.0)))
            gp = chain.get("domain_gap_prior", {}).get("gap", 0.5)
            gaps.append(float(gp))
            weights.append(float(e.get("weight", 0.1)))
        by_domain[dom] = {
            "factual":  sum(factuals)  / len(factuals),
            "semantic": sum(semantics) / len(semantics),
            "gap":      sum(gaps)      / len(gaps),
            "weight":   sum(weights)   / len(weights),
        }
    return by_domain


def _extract_thought_chains(scratch: Dict) -> Dict[str, List[Dict]]:
    """
    Per-domain thought_chain entries with nl_sha and grade.
    Returns {domain: [{nl_sha, grade, hook_key, weight}, ...]}
    """
    by_domain: Dict[str, List] = defaultdict(list)
    for dom in _DOMAIN_ORDER:
        key_candidates = [dom.lower().replace(" ", "_"), dom.lower(), dom]
        for key in key_candidates:
            for e in scratch.get(key, []):
                if not isinstance(e, dict):
                    continue
                if e.get("type") != "thought_chain":
                    continue
                meta = e.get("meta", {})
                by_domain[dom].append({
                    "nl_sha":   meta.get("nl_sha", ""),
                    "grade":    meta.get("grade", "F"),
                    "hook_key": meta.get("hook_key", ""),
                    "weight":   float(e.get("weight", 0.1)),
                })
    return dict(by_domain)


def _extract_morph_array(scratch: Dict) -> Dict[str, Dict]:
    """
    Per-domain MORPH_ARRAY entry: gap_probability, alpha_mode, network.
    """
    by_domain: Dict[str, Dict] = {}
    for e in scratch.get("_morph_array", []):
        if not isinstance(e, dict):
            continue
        meta = e.get("meta", {})
        dom  = meta.get("domain", "")
        if dom in _DOMAIN_ORDER:
            by_domain[dom] = {
                "gap_prob":   float(meta.get("gap_probability", 0.5)),
                "alpha_mode": meta.get("alpha_mode", ""),
                "network":    meta.get("network", []),
            }
    return by_domain


def _extract_baseline_anchor(scratch: Dict) -> Dict:
    for e in scratch.get("_broadcast", []):
        if isinstance(e, dict) and e.get("type") == "gguf_baseline_anchor":
            meta = e.get("meta", {})
            return {
                "gguf_sha":      meta.get("gguf_sha_key", ""),
                "avg_score":     float(e.get("weight", 0.815)),
                "tensor_count":  meta.get("tensor_count", 290),
                "param_count":   meta.get("param_count", 494_000_000),
                "content":       e.get("content", ""),
            }
    return {}


# ═══════════════════════════════════════════════════════════════════════════
# Architecture parameter derivation
# ═══════════════════════════════════════════════════════════════════════════

def _derive_rms_eps(clusters_by_domain: Dict) -> float:
    """RMS_EPS = harmonic mean of domain stds from tensor clusters (min 1e-6)."""
    stds = []
    for entries in clusters_by_domain.values():
        for e in entries:
            s = e.get("std", 0.1)
            if s > 0:
                stds.append(s)
    if not stds:
        return _RMS_EPS_DEFAULT
    # Harmonic mean → small stds dominate (conservative eps)
    harm = len(stds) / sum(1.0 / s for s in stds)
    return max(1e-6, min(harm * 0.01, 1e-4))


def _derive_rope_theta(spawn_log: List[Dict]) -> float:
    """
    ROPE_THETA from temporal chain: freq_base = 1 / normalised_mean_spawn_delta.
    Spawn events with timestamps → median delta in seconds → scale to [1000, 50000].
    """
    ts_list = []
    for ev in spawn_log:
        ts = ev.get("timestamp", "")
        if ts and len(ts) >= 15:
            try:
                dt = datetime.datetime.strptime(ts[:15], "%Y%m%d_%H%M%S")
                ts_list.append(dt.timestamp())
            except Exception:
                pass
    if len(ts_list) < 2:
        return _ROPE_THETA_DEFAULT
    ts_list.sort()
    deltas = [ts_list[i+1] - ts_list[i] for i in range(len(ts_list)-1)]
    deltas = [d for d in deltas if 0 < d < 86400]  # filter outliers
    if not deltas:
        return _ROPE_THETA_DEFAULT
    med = sorted(deltas)[len(deltas)//2]
    # Map median delta to ROPE_THETA: fast spawns → higher theta (more positional range)
    # 1s → ~50000, 60s → ~10000, 3600s → ~1000
    theta = max(1000.0, min(50000.0, 10000.0 * (60.0 / max(med, 0.1)) ** 0.3))
    return round(theta, 1)


def _derive_vocab_size(patterns_path: Path) -> int:
    """Count unique tokens across top DICT patterns as vocab proxy."""
    if not patterns_path.exists():
        return _TOP_N_PATS
    try:
        raw = json.loads(patterns_path.read_text())
        tokens = set()
        for pat in raw.values():
            meta = pat.get("metadata", {})
            t = meta.get("token") or meta.get("term") or meta.get("name") or ""
            if t:
                tokens.add(str(t).lower())
        return min(max(len(tokens), 1000), _TOP_N_PATS)
    except Exception:
        return _TOP_N_PATS


# ═══════════════════════════════════════════════════════════════════════════
# Tensor computation  —  bottom-up signal chain
# ═══════════════════════════════════════════════════════════════════════════

def _cam_to_vec(cam_sig8: List[float], dim: int) -> np.ndarray:
    """Tile and normalise cam_sig8 to a vector of length `dim`."""
    cam = np.array(cam_sig8, dtype=np.float32)
    if len(cam) < dim:
        reps = math.ceil(dim / len(cam))
        cam  = np.tile(cam, reps)[:dim]
    else:
        cam = cam[:dim]
    nrm = np.linalg.norm(cam) + 1e-8
    return (cam / nrm).astype(np.float32)


def _hash_seed(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16)


def _nl_sha_to_vec(nl_sha: str, dim: int) -> np.ndarray:
    """Convert nl_sha hex string → deterministic float32 vector."""
    rng = np.random.default_rng(seed=int(nl_sha[:8], 16) if nl_sha else 42)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def build_domain_tensors(
    domain: str,
    blk_idx: int,
    clusters: List[Dict],
    collapse: Dict,
    thought_chains: List[Dict],
    morph_arr: Dict,
    probe_grade: str,
    argue_grade: str,
    gap: float,
) -> Dict[str, np.ndarray]:
    """
    Compute all 7 per-block tensors bottom-up from scratch_pad signals.

    Bottom-up chain:
      token occurrence (top patterns) → cam_sig8 → attn_norm
      cam rotation of domain_signal  → attn_q
      existing attn_k derivation     → stays (already in prior GGUF)
      nl_sha outer products           → attn_output
      gap-gated RMS                  → ffn_norm
      hook_score × ffn_up direction  → ffn_gate
      (attn_k, attn_v, ffn_up, ffn_dn already in prior export — recomputed here for completeness)
    """
    rng = np.random.default_rng(seed=_hash_seed(domain))

    # ── Aggregate CAM signal across source blocks ──────────────────────
    if clusters:
        cam_lists = [c["cam_sig8"] for c in clusters if len(c.get("cam_sig8", [])) == 8]
        cam_arr   = np.mean(cam_lists, axis=0).astype(np.float32) if cam_lists else np.ones(8, np.float32)
        mean_std  = np.mean([c.get("std", 0.1) for c in clusters])
        mean_ent  = np.mean([c.get("entropy", 2.0) for c in clusters])
        mean_wgt  = np.mean([c.get("weight", 0.1) for c in clusters])
    else:
        cam_arr   = np.ones(8, dtype=np.float32)
        mean_std  = 0.1
        mean_ent  = 2.0
        mean_wgt  = 0.1

    pv   = _GRADE_FLOAT.get(probe_grade, 0.4)
    av   = _GRADE_FLOAT.get(argue_grade, 0.15)
    score = 1.0 - gap

    # ── Domain signal vector (same as prior export for continuity) ─────
    d_seed = np.array(
        [int(h, 16) / 15.0 for h in hashlib.sha256(domain.encode()).hexdigest()[:_EMBD_DIM]],
        dtype=np.float32
    )
    d_sig       = d_seed * score
    d_sig[0]    = score
    d_sig[1]    = pv
    d_sig[2]    = av
    d_sig[3]    = gap
    d_sig[4:12] = cam_arr  # embed CAM signature at dims 4-11

    # ── 1. attn_norm.weight  (EMBD_DIM,) ──────────────────────────────
    # RMS weights: tile cam_arr across dims, scale by 1/std (high std → lower norm weight)
    attn_norm = _cam_to_vec(cam_arr.tolist(), _EMBD_DIM)
    attn_norm *= (1.0 / (mean_std + 1e-8)) * 0.1
    attn_norm  = np.clip(attn_norm, 0.01, 10.0).astype(np.float32)

    # ── 2. attn_k.weight  (EMBD_DIM, EMBD_DIM) — key projection ──────
    attn_k = (np.outer(d_sig, d_sig) / (np.linalg.norm(np.outer(d_sig, d_sig)) + 1e-8)
              ).astype(np.float32)

    # ── 3. attn_q.weight  (EMBD_DIM, EMBD_DIM) — query projection ─────
    # Derived from cam rotation of attn_k.
    # Build a Givens-like rotation using the 8 cam values as angles.
    # Apply as a sequence of 2D rotations in pairs of dims.
    rot = np.eye(_EMBD_DIM, dtype=np.float32)
    for i, angle_mag in enumerate(cam_arr):
        theta = float(angle_mag) * math.pi / 4.0   # map [0,4] → [0, π]
        d0, d1 = (i * 2) % _EMBD_DIM, (i * 2 + 1) % _EMBD_DIM
        rot[d0, d0] =  math.cos(theta)
        rot[d0, d1] = -math.sin(theta)
        rot[d1, d0] =  math.sin(theta)
        rot[d1, d1] =  math.cos(theta)
    attn_q = (attn_k @ rot).astype(np.float32)
    # Scale by entropy: high entropy → more spread query
    attn_q *= min(mean_ent / 3.0, 1.5)
    attn_q  = attn_q.astype(np.float32)

    # ── 4. attn_v.weight  (EMBD_DIM, EMBD_DIM) — value projection ─────
    # Type distribution → value (same as prior export)
    attn_v = (np.outer(d_sig * pv, d_sig * av)).astype(np.float32)

    # ── 5. attn_output.weight  (EMBD_DIM, EMBD_DIM) — output proj ─────
    # Sum of nl_sha seeded outer products from thought_chain entries.
    # Each thought_chain's nl_sha contributes a directional component.
    attn_out = np.zeros((_EMBD_DIM, _EMBD_DIM), dtype=np.float32)
    tc_count  = 0
    for tc in thought_chains[:8]:
        nl  = tc.get("nl_sha", "")
        if not nl:
            continue
        v_a = _nl_sha_to_vec(nl, _EMBD_DIM)
        v_b = _nl_sha_to_vec(nl[::-1], _EMBD_DIM)   # reverse hash for second axis
        attn_out += np.outer(v_a, v_b) * float(tc.get("weight", 0.1))
        tc_count += 1
    if tc_count == 0:
        # Fallback: identity-like with domain scaling
        attn_out = np.eye(_EMBD_DIM, dtype=np.float32) * score * 0.05
    else:
        attn_out /= (tc_count + 1e-8)
    attn_out = attn_out.astype(np.float32)

    # ── 6. ffn_norm.weight  (EMBD_DIM,) ──────────────────────────────
    # Gap-gated: high gap → lower norm (weaker domain → conservative norms)
    ffn_norm = attn_norm * (1.0 - gap * 0.5)
    ffn_norm = np.clip(ffn_norm, 0.01, 10.0).astype(np.float32)

    # ── 7. ffn_gate.weight  (FFN_DIM, EMBD_DIM) ───────────────────────
    # Factual + semantic hook scores control gate magnitude.
    # gate_factor: high factual → wide gate, low → narrow.
    factual  = collapse.get("factual",  0.2)
    semantic = collapse.get("semantic", 0.1)
    gate_factor = (factual + semantic) / 2.0   # [0, 1]
    rng_gate = np.random.default_rng(seed=_hash_seed(domain + "_gate"))
    ffn_gate = rng_gate.standard_normal((_FFN_DIM, _EMBD_DIM)).astype(np.float32)
    ffn_gate *= gate_factor * score * 0.02
    ffn_gate  = ffn_gate.astype(np.float32)

    # ── 8. ffn_up.weight   (FFN_DIM, EMBD_DIM) ───────────────────────
    rng_up  = np.random.default_rng(seed=_hash_seed(domain + "_ffnup"))
    ffn_up  = rng_up.standard_normal((_FFN_DIM, _EMBD_DIM)).astype(np.float32)
    ffn_up *= score * 0.02

    # ── 9. ffn_down.weight  (EMBD_DIM, FFN_DIM) ——  note: renamed from ffn_dn
    rng_dn  = np.random.default_rng(seed=_hash_seed(domain + "_ffndn"))
    ffn_down = rng_dn.standard_normal((_EMBD_DIM, _FFN_DIM)).astype(np.float32)
    ffn_down *= score * 0.02

    return {
        f"blk.{blk_idx}.attn_norm.weight":   attn_norm,
        f"blk.{blk_idx}.attn_q.weight":      attn_q,
        f"blk.{blk_idx}.attn_k.weight":      attn_k,
        f"blk.{blk_idx}.attn_v.weight":      attn_v,
        f"blk.{blk_idx}.attn_output.weight": attn_out,
        f"blk.{blk_idx}.ffn_norm.weight":    ffn_norm,
        f"blk.{blk_idx}.ffn_gate.weight":    ffn_gate,
        f"blk.{blk_idx}.ffn_up.weight":      ffn_up,
        f"blk.{blk_idx}.ffn_down.weight":    ffn_down,
    }


def build_global_tensors(
    patterns_path: Path,
    domain_tensors: Dict[str, np.ndarray],
    domain_attn_norms: List[np.ndarray],
    spawn_log: List[Dict],
) -> Dict[str, np.ndarray]:
    """
    Build global tensors: token_embd, output_norm, output, morph_chain.
    token_embd: (VOCAB_SIZE, EMBD_DIM) from pattern occurrence signals.
    output_norm: mean of domain attn_norms.
    output: (N_DOMAINS, EMBD_DIM) domain output projections.
    morph_chain: (chain_depth, EMBD_DIM) spawn temporal trajectory.
    """
    # ── token_embd.weight ────────────────────────────────────────────
    print("    token_embd … ", end="", flush=True)
    embd = np.zeros((_TOP_N_PATS, _EMBD_DIM), dtype=np.float32)
    if patterns_path.exists():
        raw      = json.loads(patterns_path.read_text())
        pats     = sorted(raw.values(),
                          key=lambda p: p.get("occurrence_count", 0), reverse=True)
        max_occ  = max((p.get("occurrence_count", 1) for p in pats[:_TOP_N_PATS]), default=1)
        _TYPES   = ["VERB_FUNCTION_MAP","CLASS_TAXONOMY","SCRIPT_INGEST","MORPH_CATALOG",
                    "DICTIONARY_TERM","HIER_INDEX","KNOWLEDGE_ENTRY","SPEECH_PATTERN",
                    "IO_OBSERVATION","EXEC_CHAIN","CONSOLIDATED_TOOL","TOOL_REGISTRATION",
                    "MODULE_DOMAIN","MEASUREMENT_PATTERN","ARG_ABSORPTION","PARENT_GAP",
                    "PROBE_PATTERN","GAP_SIGNAL","SCRATCH_CANDIDATE","THOUGHT_CHAIN",
                    "WEIGHT_MIX","TF_WEIGHT","GGUF_FORMAT"]
        _TI = {t: i for i, t in enumerate(_TYPES)}
        for i, p in enumerate(pats[:_TOP_N_PATS]):
            occ       = p.get("occurrence_count", 1) / max(max_occ, 1)
            embd[i,0] = occ
            ti        = _TI.get(p.get("pattern_type",""), 0)
            if ti < _EMBD_DIM:
                embd[i, 1 + ti % (_EMBD_DIM-1)] = 1.0
            # content_hash nibbles at dims 24-31
            ch = p.get("content_hash", "0" * 8)
            for j, hc in enumerate(ch[:8]):
                embd[i, 24 + j] = int(hc, 16) / 15.0 if hc in "0123456789abcdef" else 0.0
    print(f"{embd.shape}  {embd.nbytes//1024}KB")

    # ── output_norm.weight  (EMBD_DIM,) ──────────────────────────────
    if domain_attn_norms:
        output_norm = np.mean(domain_attn_norms, axis=0).astype(np.float32)
    else:
        output_norm = np.ones(_EMBD_DIM, dtype=np.float32)

    # ── output.weight  (N_DOMAINS, EMBD_DIM) ─────────────────────────
    output = np.zeros((_N_DOMAINS, _EMBD_DIM), dtype=np.float32)
    for i, dom in enumerate(_DOMAIN_ORDER):
        k = f"blk.{i}.attn_norm.weight"
        if k in domain_tensors:
            output[i] = domain_tensors[k] * (1.0 - i * 0.02)

    # ── morph_chain.weight  (chain_depth, EMBD_DIM) ──────────────────
    n       = max(len(spawn_log), 1)
    chain   = np.zeros((n, _EMBD_DIM), dtype=np.float32)
    prev_pc = 0
    for i, ev in enumerate(spawn_log):
        pc    = int(ev.get("pattern_count") or prev_pc or 0)
        delta = (pc - prev_pc) / max(pc, 1)
        chain[i, 0] = delta
        chain[i, 1] = pc / max(spawn_log[-1].get("pattern_count") or pc or 1, 1)
        ts    = ev.get("timestamp", "")
        for j, c in enumerate(ts[:8]):
            chain[i, 2+j] = ord(c) / 127.0
        chain[i, 10] = i / max(n - 1, 1)
        prev_pc = pc

    return {
        "token_embd.weight":  embd,
        "output_norm.weight": output_norm,
        "output.weight":      output,
        "morph.chain.weight": chain,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Temporal checksum chain
# ═══════════════════════════════════════════════════════════════════════════

def build_temporal_metadata(
    scratch:       Dict,
    anchor:        Dict,
    thought_by_dom: Dict,
    ta_registry:   Dict,
    array_state:   Dict,
    patterns_sha:  str,
) -> Dict:
    """
    Assembles all temporal/checksum metadata for the GGUF KV section.
    """
    # nl_sha chain: ordered by domain → reproducible state fingerprint
    nl_sha_chain = []
    for dom in _DOMAIN_ORDER:
        for tc in thought_by_dom.get(dom, [])[:2]:
            sha = tc.get("nl_sha", "")
            if sha:
                nl_sha_chain.append(f"{dom[:4]}:{sha[:12]}")

    # kv_weights from array_state probe/argue grades
    kv_weights: Dict[str, float] = {}
    for dom, node in array_state.get("nodes", {}).items():
        pg = node.get("probe_grade", "F")
        ag = node.get("argue_grade", "F")
        kv_weights[dom] = round(
            (_GRADE_FLOAT.get(pg, 0.15) + _GRADE_FLOAT.get(ag, 0.15)) / 2, 4
        )

    # domain_regex from ta_registry if available, else empty
    ta_latest = {}
    if ta_registry:
        ts = ta_registry.get("latest")
        ta_latest = ta_registry.get("versions", {}).get(ts, {})
    domain_regex = ta_latest.get("domain_regex", {})

    # temporal_sha: SHA of the combined nl_sha_chain (reproducibility key)
    chain_str    = "|".join(nl_sha_chain)
    temporal_sha = hashlib.sha256(chain_str.encode()).hexdigest()[:16]

    return {
        "original_gguf_sha":  anchor.get("gguf_sha", ""),
        "original_avg_score": anchor.get("avg_score", 0.0),
        "patterns_sha":       patterns_sha,
        "temporal_sha":       temporal_sha,
        "nl_sha_chain":       nl_sha_chain,
        "kv_weights":         kv_weights,
        "domain_regex":       domain_regex,
        "ta_version":         ta_registry.get("latest", ""),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Main translate function
# ═══════════════════════════════════════════════════════════════════════════

def translate(out_dir: Path = _OUT_DIR, dry_run: bool = False) -> Dict:
    ts_run = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n  GGUF CONTEXT TRANSLATOR  {ts_run}")
    print(f"  {'─'*54}")

    # ── Load sources ──────────────────────────────────────────────────
    print("  Loading sources:")
    scratch    = _load_scratch()
    array_st   = _load_array_state()
    bridge     = _load_bridge()
    spawn_log  = _load_spawn_log()
    ta_reg     = _load_ta_registry()
    print(f"    scratch_pad:      {sum(len(v) for v in scratch.values() if isinstance(v,list))} entries, {len(scratch)} domains")
    print(f"    morph_array:      {len(array_st.get('nodes',{}))} domains")
    print(f"    bridge:           {len(bridge.get('domain_keys',{}))} domain keys")
    print(f"    spawn_log:        {len(spawn_log)} events")
    print(f"    ta_registry:      {'loaded' if ta_reg else 'not found (run --register first)'}")

    # patterns SHA for reproducibility
    pat_sha = hashlib.sha256(_PATTERNS.read_bytes()).hexdigest()[:16] if _PATTERNS.exists() else ""

    # ── Extract scratch signals ───────────────────────────────────────
    print("  Extracting signals:")
    clusters_by_dom  = _extract_tensor_clusters(scratch)
    collapse_by_dom  = _extract_collapse_candidates(scratch)
    thoughts_by_dom  = _extract_thought_chains(scratch)
    morph_arr_by_dom = _extract_morph_array(scratch)
    anchor           = _extract_baseline_anchor(scratch)
    print(f"    tensor_clusters:  {sum(len(v) for v in clusters_by_dom.values())} across {len(clusters_by_dom)} domains")
    print(f"    collapse_cands:   {sum(1 for v in collapse_by_dom.values() if v.get('factual',0) > 0.2)} domains with signal")
    print(f"    thought_chains:   {sum(len(v) for v in thoughts_by_dom.values())} entries")
    print(f"    baseline_anchor:  sha={anchor.get('gguf_sha','?')}  avg={anchor.get('avg_score','?')}")

    # ── Derive architecture parameters ───────────────────────────────
    print("  Deriving architecture:")
    rms_eps    = _derive_rms_eps(clusters_by_dom)
    rope_theta = _derive_rope_theta(spawn_log)
    vocab_size = _derive_vocab_size(_PATTERNS)
    print(f"    VOCAB_SIZE={vocab_size}  N_HEADS={_N_HEADS}  N_KV_HEADS={_N_KV_HEADS}")
    print(f"    EMBD_DIM={_EMBD_DIM}  FFN_DIM={_FFN_DIM}  N_LAYERS={_N_DOMAINS}")
    print(f"    ROPE_THETA={rope_theta}  RMS_EPS={rms_eps:.2e}  BOS={_BOS_ID}/EOS={_EOS_ID}/PAD={_PAD_ID}")

    architecture = {
        "arch":        "morph-omega",
        "vocab_size":  vocab_size,
        "n_layers":    _N_DOMAINS,
        "embd_dim":    _EMBD_DIM,
        "ffn_dim":     _FFN_DIM,
        "n_heads":     _N_HEADS,
        "n_kv_heads":  _N_KV_HEADS,
        "head_dim":    _HEAD_DIM,
        "rope_theta":  rope_theta,
        "rms_eps":     rms_eps,
        "bos_id":      _BOS_ID,
        "eos_id":      _EOS_ID,
        "pad_id":      _PAD_ID,
    }

    # ── Compute per-domain tensors ────────────────────────────────────
    print("  Computing domain tensors:")
    all_tensors:    Dict[str, np.ndarray] = {}
    domain_configs: Dict[str, Dict]       = {}
    attn_norms:     List[np.ndarray]      = []
    nodes          = array_st.get("nodes", {})

    for i, dom in enumerate(_DOMAIN_ORDER):
        node       = nodes.get(dom, {})
        probe_g    = node.get("probe_grade", "F")
        argue_g    = node.get("argue_grade", "F")
        gap_val    = float(node.get("composite", node.get("gap_probability", 0.5)))
        clusters   = clusters_by_dom.get(dom, [])
        collapse   = collapse_by_dom.get(dom, {})
        thoughts   = thoughts_by_dom.get(dom, [])
        morph_arr  = morph_arr_by_dom.get(dom, {})

        tensors = build_domain_tensors(
            domain=dom, blk_idx=i,
            clusters=clusters, collapse=collapse,
            thought_chains=thoughts, morph_arr=morph_arr,
            probe_grade=probe_g, argue_grade=argue_g, gap=gap_val,
        )
        all_tensors.update(tensors)
        attn_norms.append(tensors[f"blk.{i}.attn_norm.weight"])

        cam_summary = clusters[0]["cam_sig8"][:4] if clusters else []
        tc_count    = len(thoughts)
        gate_factor = (collapse.get("factual",0) + collapse.get("semantic",0)) / 2
        print(f"    blk.{i} [{dom:<18}] "
              f"probe={probe_g}  argue={argue_g}  "
              f"clusters={len(clusters):>3}  tc={tc_count}  "
              f"gate={gate_factor:.2f}  "
              f"cam={[round(c,1) for c in cam_summary]}")

        domain_configs[dom] = {
            "blk_idx":       i,
            "probe_grade":   probe_g,
            "argue_grade":   argue_g,
            "gap":           gap_val,
            "clusters_used": len(clusters),
            "thought_chains": tc_count,
            "gate_factor":   round(gate_factor, 4),
            "cam_sig8_mean": [round(float(x), 4) for x in
                              (np.mean([c["cam_sig8"] for c in clusters], axis=0)
                               if clusters else [0.0]*8)],
            "tensor_names":  list(tensors.keys()),
        }

    # ── Global tensors ────────────────────────────────────────────────
    print("  Computing global tensors:")
    globals_ = build_global_tensors(_PATTERNS, all_tensors, attn_norms, spawn_log)
    all_tensors.update(globals_)
    for k, v in globals_.items():
        print(f"    {k:<28} {str(v.shape):<20} {v.nbytes//1024}KB")

    # ── Gap prior vector (morph-omega.domain_gaps) ────────────────────
    gap_vec = np.array(
        [float(nodes.get(d, {}).get("composite", 0.5)) for d in _DOMAIN_ORDER],
        dtype=np.float32
    )
    all_tensors["morph-omega.domain_gaps"] = gap_vec

    # ── Temporal metadata ─────────────────────────────────────────────
    print("  Building temporal metadata:")
    temporal = build_temporal_metadata(
        scratch, anchor, thoughts_by_dom, ta_reg, array_st, pat_sha
    )
    print(f"    temporal_sha={temporal['temporal_sha']}  "
          f"nl_chain={len(temporal['nl_sha_chain'])} entries")
    print(f"    patterns_sha={temporal['patterns_sha']}")

    # ── Tensor stats ──────────────────────────────────────────────────
    total_tensors = len(all_tensors)
    total_params  = sum(v.size for v in all_tensors.values())
    total_bytes   = sum(v.nbytes for v in all_tensors.values())
    print(f"\n  Tensors : {total_tensors} total")
    print(f"  Params  : {total_params:,}")
    print(f"  Size    : {total_bytes/1024/1024:.2f} MB (float32)")

    # ── Assemble context JSON ─────────────────────────────────────────
    context = {
        "_meta": {
            "generated_at":        ts_run,
            "translator_version":  "001",
            "source_shas": {
                "patterns":    pat_sha,
                "original_gguf": anchor.get("gguf_sha", ""),
            },
            "tensor_count":   total_tensors,
            "param_count":    total_params,
            "size_bytes":     total_bytes,
        },
        "architecture":   architecture,
        "temporal":       temporal,
        "domain_configs": domain_configs,
        "tensor_names":   sorted(all_tensors.keys()),
    }

    if dry_run:
        print("\n  [DRY RUN] — not writing output files")
        return context

    # ── Write outputs ─────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "gguf_context_ready.json"
    npz_path  = out_dir / "gguf_tensors_ready.npz"

    json_path.write_text(json.dumps(context, indent=2))
    np.savez_compressed(str(npz_path), **{
        k.replace(".", "_").replace("-", "_"): v
        for k, v in all_tensors.items()
    })
    # Also save a name-map so export can recover tensor names from npz keys
    namemap = {
        k.replace(".", "_").replace("-", "_"): k
        for k in all_tensors.keys()
    }
    namemap_path = out_dir / "gguf_tensor_namemap.json"
    namemap_path.write_text(json.dumps(namemap, indent=2))

    print(f"\n  Written:")
    print(f"    {json_path.name}     ({json_path.stat().st_size//1024}KB)")
    print(f"    {npz_path.name}    ({npz_path.stat().st_size//1024}KB)")
    print(f"    {namemap_path.name}")
    print(f"\n  Next step:")
    print(f"    python3 pattern_master/train/export_base_to_gguf.py --from-context variants/gguf_context_ready.json")

    return context


# ═══════════════════════════════════════════════════════════════════════════
# --verify mode
# ═══════════════════════════════════════════════════════════════════════════

def verify(out_dir: Path = _OUT_DIR):
    json_path = out_dir / "gguf_context_ready.json"
    npz_path  = out_dir / "gguf_tensors_ready.npz"
    ok = True
    if not json_path.exists():
        print(f"  MISSING: {json_path}"); ok = False
    else:
        ctx = json.loads(json_path.read_text())
        arch = ctx.get("architecture", {})
        print(f"  context JSON:  OK  ({json_path.stat().st_size//1024}KB)")
        print(f"    arch: {arch}")
        print(f"    temporal_sha: {ctx.get('temporal',{}).get('temporal_sha','?')}")
        print(f"    tensors declared: {len(ctx.get('tensor_names',[]))}")
    if not npz_path.exists():
        print(f"  MISSING: {npz_path}"); ok = False
    else:
        npz = np.load(str(npz_path))
        print(f"  tensors NPZ:   OK  ({npz_path.stat().st_size//1024}KB)  {len(npz.files)} arrays")
        total_params = sum(npz[k].size for k in npz.files)
        print(f"    total params: {total_params:,}")
        # Show per-block summary
        blocks = sorted(set(
            k.split("_")[1] for k in npz.files if k.startswith("blk_")
        ))
        print(f"    blocks: {blocks}")
    return ok


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="GGUF context translator — prepare all signals for export")
    ap.add_argument("--out",      default=str(_OUT_DIR), help="Output directory (default: variants/)")
    ap.add_argument("--dry-run",  action="store_true",   help="Compute but do not write")
    ap.add_argument("--verify",   action="store_true",   help="Verify existing output files")
    ap.add_argument("--json",     action="store_true",   help="Print context JSON to stdout")
    args = ap.parse_args()

    out = Path(args.out)
    if args.verify:
        ok = verify(out)
        return 0 if ok else 1

    ctx = translate(out_dir=out, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(ctx, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
