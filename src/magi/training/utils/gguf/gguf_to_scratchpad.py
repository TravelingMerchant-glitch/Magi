#!/usr/bin/env python3
"""
gguf_to_scratchpad.py — Taxonomy-driven GGUF tensor → scratchpad seed

Probes a GGUF artifact against the morph taxonomy and live session/game signals
to produce scratchpad entries that carry:
  - hook_entry  : which HR-XX hook seed is most activated (from control_surfaces.json)
  - axis_chain  : 6W1H traversal order derived from that hook's attn_tensor bias
  - salience    : blended weight from tensor entropy + probe grade

Domain assignment is taxonomy-grounded via control_surfaces.json, not hardcoded.
7 hook seeds are MULTIPLIER entry points for infinite 6W1H recursive depth — not a ceiling.

Probes:
  1. GGUF tensors      → gguf_tensor_cluster entries (hook_entry + axis_chain)
  2. Session JSONL     → session_anchor entries  (salience_gate >= 0.7, no conflict_flag)
  3. Game run JSONL    → game_confirmed_route / routing_gap entries
  4. Domain probe files → thought_chain + weight_mix entries (if probe dir present)

Output:
  <dist>/audit/scratch_pad.json        (appended, deduplicated)
  <dist>/audit/gguf_seed_report.json   (per-run summary)
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from gguf import GGUFReader

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE     = Path(__file__).parent
_SANDBOX  = _HERE.parent.parent          # tools/gguf/ → tools/ → sandbox/
_BUILD    = _SANDBOX / "main" / "build"
_DIST     = _SANDBOX / "main" / "dist"
_DATA     = _SANDBOX / "main" / "data"
_AUDIT    = _DIST / "audit"

# ── 6W1H axis index → name mapping ───────────────────────────────────────────
AXES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]

# ── Grade → weight ────────────────────────────────────────────────────────────
GRADE_WEIGHT = {"A+": 1.0, "A": 0.88, "B": 0.74, "C": 0.55, "D": 0.34, "F": 0.10}

# ── Cam quantisation levels ───────────────────────────────────────────────────
LEVELS = [0.0, 0.7, 1.4, 2.0]


# ─────────────────────────────────────────────────────────────────────────────
# Control-surfaces loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_control_surfaces() -> Tuple[List[dict], List[dict]]:
    """
    Returns (hook_points, domain_families) from control_surfaces.json.

    hook_points: list of {hook_id, uni_router_path, attn_tensor[7], ...}
    domain_families: list of {domain, attn_tensor[7], ...}
    """
    cs_path = _BUILD / "control_surfaces.json"
    if not cs_path.exists():
        return [], []
    cs = json.loads(cs_path.read_text())
    hooks_block = cs.get("morph_os_attn_hooks", {})
    hook_points = hooks_block.get("uni_router_attr_hooks", {}).get("hook_points", [])
    domain_families = hooks_block.get("attn_tensor_domain_keys", {}).get("domains", [])
    return hook_points, domain_families


def _cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two equal-length lists."""
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / (na * nb)


def _nearest_hook(sig7: List[float], hook_points: List[dict]) -> dict:
    """Return the hook_point entry whose attn_tensor is nearest to sig7."""
    best, best_sim = None, -1.0
    for hp in hook_points:
        sim = _cosine(sig7, hp["attn_tensor"])
        if sim > best_sim:
            best_sim = sim
            best = hp
    return best or {}


def _nearest_domain(sig7: List[float], domain_families: List[dict]) -> str:
    """Return the domain name whose attn_tensor is nearest to sig7."""
    best_name, best_sim = "general", -1.0
    for df in domain_families:
        sim = _cosine(sig7, df["attn_tensor"])
        if sim > best_sim:
            best_sim = sim
            best_name = df["domain"]
    return best_name


def _axis_chain(attn_tensor: List[float]) -> List[str]:
    """Return 6W1H axes sorted by descending attn_tensor weight."""
    indexed = sorted(enumerate(attn_tensor), key=lambda x: -x[1])
    return [AXES[i] for i, _ in indexed if i < len(AXES)]


# ─────────────────────────────────────────────────────────────────────────────
# Tensor stat extraction  (unchanged from original — proven)
# ─────────────────────────────────────────────────────────────────────────────

def _level_snap(val: float) -> float:
    idx = min(3, max(0, int(round(val * 3))))
    return LEVELS[idx]


def _shannon_entropy(vals: List[float]) -> float:
    total = sum(v for v in vals if v > 0) or 1.0
    return -sum((v / total) * math.log2(v / total) for v in vals if v > 0)


def _classify_mode(entropy: float, n: int = 8) -> str:
    max_h = math.log2(n) if n > 1 else 1.0
    return "omega" if (entropy / max_h) >= 0.5 else "alpha"


def _attn_norm_stats(tensor) -> dict:
    arr = np.array(tensor.data, dtype=np.float32).flatten()
    stride = max(1, len(arr) // 8)
    samples = [float(arr[i * stride]) for i in range(8)]
    max_abs = max(abs(v) for v in samples) or 1.0
    normed = [abs(v) / max_abs for v in samples]
    return {
        "mean":    float(arr.mean()),
        "std":     float(arr.std()),
        "min":     float(arr.min()),
        "max":     float(arr.max()),
        "n_vals":  len(arr),
        "sig8":    [_level_snap(v) for v in normed],
        "entropy": _shannon_entropy(normed),
    }


def _q8_proxy_stats(tensor) -> dict:
    raw = np.frombuffer(bytes(tensor.data), dtype=np.uint8)
    n = len(raw)
    stride = max(1, n // 2048)
    sample = raw[::stride].astype(np.float32)
    centred = sample - 128.0
    chunk = max(1, len(centred) // 8)
    sig8_raw = [float(centred[i * chunk: (i + 1) * chunk].mean()) for i in range(8)]
    max_abs = max(abs(v) for v in sig8_raw) or 1.0
    normed = [abs(v) / max_abs for v in sig8_raw]
    return {
        "mean":    float(sample.mean()),
        "std":     float(sample.std()),
        "n_bytes": n,
        "sig8":    [_level_snap(v) for v in normed],
        "entropy": _shannon_entropy(normed),
    }


def _short_id(src: str) -> str:
    return hashlib.sha256(src.encode()).hexdigest()[:12]


# ─────────────────────────────────────────────────────────────────────────────
# GGUF path resolution
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_gguf(cli_arg: Optional[str] = None) -> Path:
    """Resolve GGUF path: CLI arg → latest build_vNNN → error."""
    if cli_arg:
        p = Path(cli_arg)
        if p.exists():
            return p
        raise FileNotFoundError(f"GGUF not found: {cli_arg}")

    # Scan dist/ for build_vNNN dirs, newest first
    candidates = sorted(_DIST.glob("build_v*/*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0]

    raise FileNotFoundError(
        "No GGUF found. Pass a path as argument or export one to main/dist/build_vNNN/"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session JSONL probe
# ─────────────────────────────────────────────────────────────────────────────

def _load_session_anchors(gguf_sha: str, hook_points: List[dict]) -> List[dict]:
    """
    Scan session JSONL for high-confidence, conflict-free hops.
    Returns scratchpad entries of type "session_anchor".

    Criteria: model turns where cot_trace step has
      salience_gate >= 0.7 AND conflict_flag == False
    """
    entries = []
    seen_ids: set = set()

    sessions_dir = _DIST / "sessions"
    if not sessions_dir.exists():
        return entries

    for p in sorted(sessions_dir.glob("*.jsonl")):
        try:
            for line in p.read_text().splitlines():
                r = json.loads(line)
                if r.get("role") != "model":
                    continue
                for step in r.get("cot_trace", []):
                    sg = step.get("salience_gate", 0.0)
                    cf = step.get("conflict_flag", True)
                    if sg >= 0.7 and not cf:
                        node_id   = step.get("node", "")
                        axis      = step.get("axis", "")
                        axis_next = step.get("axis_next", "")
                        comp      = step.get("compartment", "")

                        uid = _short_id(f"sa_{gguf_sha[:8]}_{node_id}_{axis}_{step.get('step',0)}")
                        if uid in seen_ids:
                            continue
                        seen_ids.add(uid)

                        # Nearest hook seed from axis index
                        axis_idx = AXES.index(axis) if axis in AXES else 0
                        proxy7 = [0.0] * 7
                        proxy7[axis_idx] = sg
                        nearest = _nearest_hook(proxy7, hook_points)

                        entries.append({
                            "id":      uid,
                            "type":    "session_anchor",
                            "content": (
                                f"node={node_id} axis={axis}→{axis_next} "
                                f"sg={sg:.3f} compartment={comp}"
                            ),
                            "origin":  f"session_{p.stem}",
                            "weight":  round(sg, 4),
                            "ttl":     20,
                            "meta": {
                                "node_id":      node_id,
                                "axis":         axis,
                                "axis_next":    axis_next,
                                "salience_gate": sg,
                                "compartment":  comp,
                                "hook_entry":   nearest.get("hook_id", ""),
                                "hook_path":    nearest.get("uni_router_path", ""),
                                "axis_chain":   _axis_chain(nearest.get("attn_tensor", [0.5] * 7)),
                                "session_file": p.name,
                                "gguf_sha_key": gguf_sha[:16],
                            },
                        })
        except Exception:
            pass

    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Game run JSONL probe
# ─────────────────────────────────────────────────────────────────────────────

def _load_game_signals(gguf_sha: str, hook_points: List[dict]) -> List[dict]:
    """
    Scan game_run JSONL for routing confirmations and failures.
    gate=="G" → game_confirmed_route (TTL=10)
    gate=="R" → routing_gap         (TTL=3)
    """
    entries = []
    seen_ids: set = set()

    guides_dir = _DATA / "guides"
    if not guides_dir.exists():
        return entries

    for p in sorted(guides_dir.glob("game_run_*.jsonl")):
        try:
            for line in p.read_text().splitlines():
                r = json.loads(line)
                gate = r.get("gate", "")
                if gate not in ("G", "R"):
                    continue
                pred_node  = r.get("pred_node", "")
                pred_score = r.get("pred_score", 0.0)
                guide_id   = r.get("guide_id", "")

                uid = _short_id(f"gr_{gguf_sha[:8]}_{guide_id}_{pred_node}_{gate}")
                if uid in seen_ids:
                    continue
                seen_ids.add(uid)

                # Proxy hook using pred_score as a uniform 7-dim signal → find nearest hook
                proxy7 = [float(pred_score)] * 7
                nearest = _nearest_hook(proxy7, hook_points)

                entry_type = "game_confirmed_route" if gate == "G" else "routing_gap"
                ttl        = 10 if gate == "G" else 3
                weight     = round(min(1.0, pred_score * 20), 4)  # scale low raw scores

                entries.append({
                    "id":      uid,
                    "type":    entry_type,
                    "content": (
                        f"guide={guide_id} gate={gate} "
                        f"pred_node={pred_node} score={pred_score:.5f}"
                    ),
                    "origin":  f"game_{p.stem}",
                    "weight":  weight,
                    "ttl":     ttl,
                    "meta": {
                        "guide_id":   guide_id,
                        "gate":       gate,
                        "pred_node":  pred_node,
                        "pred_score": pred_score,
                        "hook_entry": nearest.get("hook_id", ""),
                        "hook_path":  nearest.get("uni_router_path", ""),
                        "axis_chain": _axis_chain(nearest.get("attn_tensor", [0.5] * 7)),
                        "top3":       r.get("top3", []),
                        "gguf_sha_key": gguf_sha[:16],
                    },
                })
        except Exception:
            pass

    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Tensor cluster entries
# ─────────────────────────────────────────────────────────────────────────────

def _make_tensor_entry(
    blk_i:     int,
    role:      str,
    stats:     dict,
    gguf_sha:  str,
    hook:      dict,
    domain:    str,
    probe_grade: Optional[str] = None,
    probe_score: int = 0,
) -> dict:
    weight      = GRADE_WEIGHT.get(probe_grade or "C", 0.55)
    ent_weight  = min(1.0, stats.get("entropy", 0.0) / 3.0)
    blended     = round((weight + ent_weight) / 2.0, 4)
    mode        = _classify_mode(stats.get("entropy", 0.0))
    axis_order  = _axis_chain(hook.get("attn_tensor", [0.5] * 7))

    tensor_label = f"blk.{blk_i}.{role}" if blk_i >= 0 else role
    content = (
        f"{tensor_label} | domain={domain} | "
        f"hook={hook.get('hook_id','')} | "
        f"std={stats.get('std', 0):.4f} | entropy={stats.get('entropy', 0):.3f} | "
        f"mode={mode} | axes={axis_order[:3]}"
    )
    uid = _short_id(f"gguf_{gguf_sha[:16]}_blk{blk_i}_{role}")
    return {
        "id":      uid,
        "type":    "gguf_tensor_cluster",
        "content": content,
        "origin":  f"gguf_{gguf_sha[:16]}",
        "weight":  blended,
        "ttl":     12,
        "meta": {
            "grade":            probe_grade or "C",
            "avg_domain_score": round(probe_score / 100.0, 4),
            "tensor_group":     role.split(".")[0],
            "block_idx":        blk_i,
            "gguf_sha_key":     gguf_sha[:16],
            "cam_sig8":         stats.get("sig8", []),
            "entropy":          round(stats.get("entropy", 0.0), 4),
            "mode":             mode,
            "n_params":         stats.get("n_vals", stats.get("n_bytes", 0)),
            "domain":           domain,
            "hook_entry":       hook.get("hook_id", ""),
            "hook_path":        hook.get("uni_router_path", ""),
            "axis_chain":       axis_order,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Domain probe files (backward compat — probe dir optional)
# ─────────────────────────────────────────────────────────────────────────────

def _load_domain_grades(probe_dir: Optional[Path]) -> Dict[str, dict]:
    """
    Parse domain_*.txt files from probe_dir if present.
    Returns {domain_name: {grade, score, hooks: {HookKey: {...}}}}
    Gracefully returns empty dict if probe_dir is None or missing.
    """
    result: Dict[str, dict] = {}
    if probe_dir is None or not probe_dir.exists():
        return result

    for p in sorted(probe_dir.glob("domain_*.txt")):
        domain = None
        grade  = None
        score  = 0
        hooks: Dict[str, dict] = {}
        try:
            text = p.read_text(errors="replace")
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("Overall:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        grade = parts[1]
                        if len(parts) >= 3:
                            try:
                                score = int(parts[2].strip("()").split("/")[0])
                            except Exception:
                                pass
                elif line.startswith("-") and "|" in line:
                    inner     = line.lstrip("-").lstrip("0123456789").strip().strip('"')
                    hook_name = inner.split(":")[0].strip()
                    h_score = 0
                    h_detail = ""
                    h_pattern = ""
                    for seg in [s.strip() for s in inner.split("|")]:
                        if seg.startswith("Score:"):
                            try:
                                h_score = int(seg.split(":")[1].strip())
                            except Exception:
                                pass
                        elif seg.startswith("REASON:"):
                            reason = seg[7:].strip()
                            if "{" in reason and "}" in reason:
                                h_detail  = reason[:reason.index("{")].strip()
                                h_pattern = reason[reason.index("{"):].strip()
                            else:
                                h_detail = reason
                    if h_score >= 90:   h_grade = "A+"
                    elif h_score >= 80: h_grade = "A"
                    elif h_score >= 70: h_grade = "B"
                    elif h_score >= 55: h_grade = "C"
                    elif h_score >= 40: h_grade = "D"
                    else:               h_grade = "F"
                    if hook_name:
                        hooks[hook_name] = {
                            "score": h_score, "grade": h_grade,
                            "detail": h_detail, "pattern": h_pattern,
                        }
                elif "Domain:" in line and domain is None:
                    domain = line.split("Domain:")[-1].strip()
        except Exception:
            pass

        if domain is None:
            parts = p.stem.split("_")
            if len(parts) >= 2:
                domain = parts[1]

        if domain and grade:
            if domain not in result or score > result[domain].get("score", 0):
                result[domain] = {"grade": grade, "score": score, "hooks": hooks}

    return result


def _make_hook_entry(
    domain:       str,
    probe_domain: str,
    hook_key:     str,
    hook_data:    dict,
    gguf_sha:     str,
    nearest_hook: dict,
) -> dict:
    grade  = hook_data.get("grade", "C")
    h_score = hook_data.get("score", 55)
    weight = round(GRADE_WEIGHT.get(grade, 0.55), 4)
    content = (
        f"{hook_key}: {grade} | Score: {h_score} | "
        f"{hook_data.get('detail', '')} {hook_data.get('pattern', '')}"
    ).strip()
    uid = _short_id(f"gguf_{gguf_sha[:16]}_{probe_domain}_{hook_key}")
    return {
        "id":      uid,
        "type":    "thought_chain",
        "content": content,
        "origin":  f"gguf_{gguf_sha[:16]}",
        "weight":  weight,
        "ttl":     15,
        "meta": {
            "grade":            grade,
            "avg_domain_score": round(h_score / 100.0, 4),
            "hook_key":         hook_key,
            "probe_domain":     probe_domain,
            "domain":           domain,
            "gguf_sha_key":     gguf_sha[:16],
            "hook_entry":       nearest_hook.get("hook_id", ""),
            "hook_path":        nearest_hook.get("uni_router_path", ""),
            "axis_chain":       _axis_chain(nearest_hook.get("attn_tensor", [0.5] * 7)),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# WEIGHT_MIX — taxonomy-domain fusion entries
# ─────────────────────────────────────────────────────────────────────────────

def _create_weight_mix_entries(
    new_entries:    Dict[str, List[dict]],
    blocks:         Dict[int, Dict[str, object]],
    other_tensors:  Dict[str, object],
    domain_grades:  Dict[str, dict],
    gguf_sha:       str,
    hook_points:    List[dict],
    domain_families: List[dict],
) -> int:
    """
    Taxonomy-domain WEIGHT_MIX: for each probe domain, fuse top-5 entropy layers
    with hook scores, assigning domain via taxonomy not hardcoded buckets.
    Each entry includes hook_entry + axis_chain from nearest HR-XX seed.
    """
    count = 0

    for probe_domain, dv in domain_grades.items():
        hooks = dv.get("hooks", {})
        if not hooks:
            continue

        layer_stats = []
        # Standard blk.N.role tensors
        for blk_i in sorted(blocks.keys()):
            for role, tensor in blocks[blk_i].items():
                try:
                    stats = _attn_norm_stats(tensor) if "norm" in role else _q8_proxy_stats(tensor)
                    sig7  = stats["sig8"][:7]
                    dom   = _nearest_domain(sig7, domain_families)
                    layer_stats.append({
                        "layer_name": f"blk.{blk_i}.{role}",
                        "domain":     dom,
                        "mean":       round(stats.get("mean", 0), 4),
                        "std":        round(stats.get("std", 0), 4),
                        "entropy":    round(stats.get("entropy", 0), 4),
                        "sig7":       sig7,
                    })
                except Exception:
                    pass
        # Named tensors (morph.*, token.*, etc.)
        for tname, tensor in other_tensors.items():
            try:
                stats = _attn_norm_stats(tensor)
                sig7  = stats["sig8"][:7]
                dom   = _nearest_domain(sig7, domain_families)
                layer_stats.append({
                    "layer_name": tname,
                    "domain":     dom,
                    "mean":       round(stats.get("mean", 0), 4),
                    "std":        round(stats.get("std", 0), 4),
                    "entropy":    round(stats.get("entropy", 0), 4),
                    "sig7":       sig7,
                })
            except Exception:
                pass

        layer_stats.sort(key=lambda x: x["entropy"], reverse=True)
        top_layers = layer_stats[:5]
        if not top_layers:
            continue

        # Best hook for this probe domain's top layer
        nearest = _nearest_hook(top_layers[0].get("sig7", [0.5] * 7), hook_points)
        scratch_domain = top_layers[0]["domain"]

        hook_scores = {hk: round(hd.get("score", 0) / 100.0, 4) for hk, hd in hooks.items()}
        chain_parts = [f"layer:{ls['layer_name']} entropy={ls['entropy']:.3f}" for ls in top_layers]
        chain_parts += [f"hook:{hk} score={hs:.3f}" for hk, hs in sorted(hook_scores.items(), key=lambda x: -x[1])]
        inference_chain = " → ".join(chain_parts)

        weight_vector = [ls["entropy"] for ls in top_layers] + [hs for _, hs in sorted(hook_scores.items())]
        wv_max = max(weight_vector) if weight_vector else 1.0
        weight_vector = [round(v / wv_max, 4) if wv_max > 0 else 0.0 for v in weight_vector]

        base_weight  = GRADE_WEIGHT.get(dv.get("grade", "C"), 0.55)
        top_entropy  = top_layers[0]["entropy"] if top_layers else 0.0
        blended      = round(min(1.0, (base_weight + min(1.0, top_entropy / 3.0)) / 2.0), 4)
        uid          = _short_id(f"wmix_{gguf_sha[:16]}_{probe_domain}")
        content      = (
            f"WEIGHT_MIX[{probe_domain}] domain={scratch_domain} "
            f"hook={nearest.get('hook_id','')} "
            f"layers={len(top_layers)} hooks={len(hook_scores)} "
            f"top_entropy={top_layers[0]['entropy']:.3f}"
        )

        entry = {
            "id":      uid,
            "type":    "weight_mix",
            "content": content,
            "origin":  f"gguf_{gguf_sha[:16]}",
            "weight":  blended,
            "ttl":     20,
            "meta": {
                "pattern_type":    "WEIGHT_MIX",
                "gguf_sha":        gguf_sha,
                "probe_domain":    probe_domain,
                "domain":          scratch_domain,
                "hook_entry":      nearest.get("hook_id", ""),
                "hook_path":       nearest.get("uni_router_path", ""),
                "axis_chain":      _axis_chain(nearest.get("attn_tensor", [0.5] * 7)),
                "tensor_layers":   top_layers,
                "hook_scores":     hook_scores,
                "inference_chain": inference_chain,
                "weight_vector":   weight_vector,
                "grade":           dv.get("grade", "C"),
                "score":           dv.get("score", 0),
            },
        }

        new_entries.setdefault(scratch_domain, []).append(entry)
        count += 1

    return count


# ─────────────────────────────────────────────────────────────────────────────
# Global anchor (computed from GGUFReader, not hardcoded)
# ─────────────────────────────────────────────────────────────────────────────

def _make_global_anchor(
    gguf_sha:       str,
    domain_grades:  Dict[str, dict],
    tensor_count:   int,
    block_count:    int,
    param_count:    int,
    dtype_counts:   Dict[str, int],
) -> dict:
    overall_scores = [v["score"] for v in domain_grades.values() if v.get("score")]
    avg_score      = sum(overall_scores) / len(overall_scores) if overall_scores else 0
    best_domain    = max(domain_grades, key=lambda d: domain_grades[d].get("score", 0)) if domain_grades else "?"
    worst_domain   = min(domain_grades, key=lambda d: domain_grades[d].get("score", 0)) if domain_grades else "?"

    uid = _short_id(f"gguf_anchor_{gguf_sha[:16]}")
    return {
        "id":      uid,
        "type":    "gguf_baseline_anchor",
        "content": (
            f"GGUF_SHA={gguf_sha[:16]} | "
            f"avg_score={avg_score:.1f} | "
            f"best={best_domain}({domain_grades.get(best_domain,{}).get('grade','?')}) | "
            f"worst={worst_domain}({domain_grades.get(worst_domain,{}).get('grade','?')}) | "
            f"tensors={tensor_count} blks={block_count} params={param_count}"
        ),
        "origin":  f"gguf_{gguf_sha[:16]}",
        "weight":  round(avg_score / 100.0, 4) if avg_score else 0.5,
        "ttl":     99,
        "meta": {
            "grade":            "B",
            "avg_domain_score": round(avg_score / 100.0, 4) if avg_score else 0.5,
            "gguf_sha_key":     gguf_sha[:16],
            "domain_count":     len(domain_grades),
            "tensor_count":     tensor_count,
            "block_count":      block_count,
            "param_count":      param_count,
            "dtype_counts":     dtype_counts,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    cli_gguf = sys.argv[1] if len(sys.argv) > 1 else None
    cli_probe_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None

    print("=" * 72)
    print("  gguf_to_scratchpad  —  taxonomy-driven GGUF → scratchpad seed")
    print("=" * 72)

    # ── 0. Load taxonomy control surfaces ────────────────────────────────────
    hook_points, domain_families = _load_control_surfaces()
    print(f"  Hook seeds loaded  : {len(hook_points)} ({', '.join(h['hook_id'] for h in hook_points)})")
    print(f"  Domain families    : {len(domain_families)} ({', '.join(d['domain'] for d in domain_families)})")
    if not hook_points:
        print("  [warn] No hook_points — domain routing will use 'general' fallback")

    # ── 1. Resolve GGUF and compute SHA ──────────────────────────────────────
    gguf_path = _resolve_gguf(cli_gguf)
    print(f"\n  GGUF path : {gguf_path}")

    import hashlib as _hl
    print("  Computing GGUF SHA-256 (may take a moment for large files)...")
    gguf_sha = _hl.sha256(gguf_path.read_bytes()).hexdigest()
    print(f"  GGUF SHA  : {gguf_sha[:32]}...")

    # ── 2. Load probe domain grades (optional) ────────────────────────────────
    probe_dir = cli_probe_dir
    domain_grades = _load_domain_grades(probe_dir)
    print(f"\n  Probe domains : {len(domain_grades)}" + (
        " (no probe dir)" if not domain_grades else ""
    ))
    for d, v in sorted(domain_grades.items(), key=lambda x: -x[1].get("score", 0)):
        print(f"    {d:<22} {v['grade']:<3} {v['score']:>3}/100  hooks={len(v.get('hooks',{}))}")

    # ── 3. Read GGUF tensors ─────────────────────────────────────────────────
    print(f"\n  Loading GGUF tensors...")
    reader = GGUFReader(str(gguf_path))
    blocks: Dict[int, Dict[str, object]] = {}
    other_tensors: Dict[str, object] = {}  # non-blk tensors (morph.*, token.*, etc.)
    dtype_counts: Dict[str, int] = {}
    total_params = 0
    for t in reader.tensors:
        dtype_name = str(getattr(t, "tensor_type", "unknown")).split(".")[-1]
        dtype_counts[dtype_name] = dtype_counts.get(dtype_name, 0) + 1
        total_params += int(np.prod(list(t.shape)))
        parts = t.name.split(".")
        if parts[0] == "blk" and len(parts) >= 3:
            blk_i = int(parts[1])
            role  = ".".join(parts[2:])
            blocks.setdefault(blk_i, {})[role] = t
        else:
            other_tensors[t.name] = t

    tensor_count = len(reader.tensors)
    block_count  = len(blocks)
    print(f"  Tensors: {tensor_count}  Blocks: {block_count}  Named: {len(other_tensors)}  Params: {total_params:,}")
    print(f"  Dtypes : {dtype_counts}")
    if other_tensors:
        print(f"  Non-blk tensors: {list(other_tensors.keys())}")

    # ── 4. Build scratchpad entries ───────────────────────────────────────────
    new_entries: Dict[str, List[dict]] = {}

    # ── 4a. Tensor cluster entries ────────────────────────────────────────────
    print("\n  Processing tensor clusters...")
    tensor_entries = 0

    # Standard LLM blk.N.role tensors
    for blk_i in sorted(blocks.keys()):
        for role, tensor in blocks[blk_i].items():
            try:
                stats = _attn_norm_stats(tensor) if "norm" in role else _q8_proxy_stats(tensor)
                sig7  = stats["sig8"][:7]
                hook  = _nearest_hook(sig7, hook_points)
                dom   = _nearest_domain(sig7, domain_families)
                entry = _make_tensor_entry(blk_i, role, stats, gguf_sha, hook, dom)
                new_entries.setdefault(dom, []).append(entry)
                tensor_entries += 1
            except Exception as exc:
                print(f"    [warn] blk.{blk_i}.{role}: {exc}")

    # Morph taxonomy GGUF: token.embd.weight, morph.*, etc.
    for tname, tensor in other_tensors.items():
        try:
            stats = _attn_norm_stats(tensor)
            sig7  = stats["sig8"][:7]
            hook  = _nearest_hook(sig7, hook_points)
            dom   = _nearest_domain(sig7, domain_families)
            # Use block_idx=-1 to signal a named tensor
            entry = _make_tensor_entry(-1, tname, stats, gguf_sha, hook, dom)
            entry["meta"]["named_tensor"] = tname
            new_entries.setdefault(dom, []).append(entry)
            tensor_entries += 1
        except Exception as exc:
            print(f"    [warn] {tname}: {exc}")

    print(f"  Tensor cluster entries: {tensor_entries}")

    # ── 4b. Session anchors ───────────────────────────────────────────────────
    session_entries = _load_session_anchors(gguf_sha, hook_points)
    for e in session_entries:
        dom = e["meta"].get("hook_path", "general").split(".")[0].lower() or "general"
        new_entries.setdefault("session_signals", []).append(e)
    print(f"  Session anchor entries: {len(session_entries)}")

    # ── 4c. Game run signals ──────────────────────────────────────────────────
    game_entries = _load_game_signals(gguf_sha, hook_points)
    for e in game_entries:
        new_entries.setdefault("routing_signals", []).append(e)
    g_confirmed = sum(1 for e in game_entries if e["type"] == "game_confirmed_route")
    g_gaps      = sum(1 for e in game_entries if e["type"] == "routing_gap")
    print(f"  Game signal entries  : {len(game_entries)}  (confirmed={g_confirmed} gaps={g_gaps})")

    # ── 4d. Thought chain entries from probe hooks ────────────────────────────
    hook_entries = 0
    for probe_domain, dv in domain_grades.items():
        for hook_key, hook_data in dv.get("hooks", {}).items():
            # Find nearest HR-XX for this hook signal
            h_score = hook_data.get("score", 55)
            proxy7  = [h_score / 100.0] * 7
            nearest = _nearest_hook(proxy7, hook_points)
            dom     = _nearest_domain(proxy7, domain_families)
            entry   = _make_hook_entry(dom, probe_domain, hook_key, hook_data, gguf_sha, nearest)
            new_entries.setdefault(dom, []).append(entry)
            hook_entries += 1
    print(f"  Hook thought_chain entries: {hook_entries}")

    # ── 4e. WEIGHT_MIX entries ────────────────────────────────────────────────
    wm_count = _create_weight_mix_entries(
        new_entries, blocks, other_tensors, domain_grades, gguf_sha, hook_points, domain_families
    )
    print(f"  Weight-mix entries: {wm_count}")

    # ── 4f. Global anchor (real stats from GGUFReader) ────────────────────────
    anchor = _make_global_anchor(gguf_sha, domain_grades, tensor_count, block_count, total_params, dtype_counts)
    new_entries.setdefault("_broadcast", []).append(anchor)

    # ── 5. Merge into scratch_pad.json ────────────────────────────────────────
    _AUDIT.mkdir(parents=True, exist_ok=True)
    scratch_path = _AUDIT / "scratch_pad.json"
    report_path  = _AUDIT / "gguf_seed_report.json"

    existing: dict = {}
    if scratch_path.exists():
        try:
            existing = json.loads(scratch_path.read_text())
        except Exception:
            existing = {}

    existing_ids: set = set()
    for elist in existing.values():
        if isinstance(elist, list):
            for e in elist:
                if isinstance(e, dict) and "id" in e:
                    existing_ids.add(e["id"])

    added_total = 0
    skipped_dup = 0
    for domain, elist in new_entries.items():
        existing.setdefault(domain, [])
        for entry in elist:
            if entry["id"] in existing_ids:
                skipped_dup += 1
                continue
            existing[domain].append(entry)
            existing_ids.add(entry["id"])
            added_total += 1

    scratch_path.write_text(json.dumps(existing, indent=2))
    print(f"\n  scratch_pad.json → {scratch_path}")
    print(f"    Added  : {added_total}")
    print(f"    Skipped: {skipped_dup} duplicates")

    for domain, elist in sorted(existing.items()):
        if isinstance(elist, list) and elist:
            gguf_seeded = sum(1 for e in elist if e.get("origin", "").startswith("gguf_"))
            print(f"    [{domain:<28}] total={len(elist)}  gguf_seeded={gguf_seeded}")

    # ── 6. Write seed report ─────────────────────────────────────────────────
    import datetime
    report = {
        "generated":          datetime.datetime.now().isoformat(),
        "gguf_sha":           gguf_sha,
        "gguf_sha_key":       gguf_sha[:16],
        "gguf_file":          str(gguf_path),
        "tensor_entries":     tensor_entries,
        "hook_entries":       hook_entries,
        "session_entries":    len(session_entries),
        "game_entries":       len(game_entries),
        "total_added":        added_total,
        "domain_counts":      {d: len(v) for d, v in existing.items() if isinstance(v, list)},
        "probe_grades":       {d: {"grade": v["grade"], "score": v["score"]} for d, v in domain_grades.items()},
        "gguf_summary": {
            "tensors":   tensor_count,
            "blocks":    block_count,
            "params":    total_params,
            "dtypes":    dtype_counts,
        },
        "hook_seeds":         [h["hook_id"] for h in hook_points],
        "domain_families":    [d["domain"] for d in domain_families],
    }
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\n  Report → {report_path}")

    # ── 7. Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  SEED COMPLETE")
    print(f"  {added_total} entries added across {len([d for d in new_entries if new_entries.get(d)])} domains")
    print(f"  Tensor clusters  : {tensor_entries}  (taxonomy domain routing via cosine to HR-01..HR-07)")
    print(f"  Session anchors  : {len(session_entries)}  (salience_gate >= 0.7, no conflict_flag)")
    print(f"  Game signals     : {len(game_entries)}   (gate=G: confirmed, gate=R: routing gap TTL=3)")
    print(f"  Thought chains   : {hook_entries}  (probe domain hooks → nearest HR-XX seed)")
    print(f"  Global anchor    : 1  (real tensor/block/param counts from GGUFReader)")


if __name__ == "__main__":
    main()
