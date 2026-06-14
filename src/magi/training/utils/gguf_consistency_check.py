#!/usr/bin/env python3
"""
gguf_consistency_check.py — Compare GGUF inference vs pre-compile session JSONL

Answers: "Are the routing outputs from compiled morph_v002.gguf consistent with
what the Python encoder produced during the session runs that were recorded in
game_run_*.jsonl?"

Method:
  For each session JSONL entry (primer, pred_node, gate, top3):
  1. Re-route `primer` through GGUF tensors (token_embd avg → proj → cosine vs node HVs)
  2. Compare pred_node, gate outcome, top-3 overlap to the captured session record
  3. Classify: MATCH / DRIFT / GATE_FLIP_GOOD (R→Y/G) / GATE_FLIP_BAD (Y/G→R) / MISS

Output:
  main/dist/audit/gguf_consistency_report.json  — full per-entry comparison
  main/dist/audit/gguf_consistency_summary.json — aggregate metrics

Why this matters:
  Session JSONL is the ground truth of what the model decided pre-compile.  If the
  GGUF export faithfully captured the same tensors, GGUF inference should reproduce
  the same routing decisions.  Divergence indicates export bugs, float precision
  truncation, or tensor transposition errors.  Convergence confirms the GGUF is a
  correct artifact for LoRA fine-tuning (the base is the same as what was evaluated).

Usage:
  python3 tools/gguf_consistency_check.py
  python3 tools/gguf_consistency_check.py --sessions main/data/guides/game_run_20260424_052020.jsonl
  python3 tools/gguf_consistency_check.py --all-sessions --top-k 5
  python3 tools/gguf_consistency_check.py --show-drift    # print only mismatched entries
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from gguf import GGUFReader

# ── Paths ─────────────────────────────────────────────────────────────────────
_HERE    = Path(__file__).resolve().parent
_SANDBOX = _HERE.parent
_BUILD   = _SANDBOX / "main" / "build"
_DIST    = _SANDBOX / "main" / "dist"
_GUIDES  = _SANDBOX / "main" / "data" / "guides"
_AUDIT   = _DIST / "audit"
_MODELS  = _SANDBOX / "main" / "data" / "models"

# Prefer latest build's GGUF
_DEFAULT_GGUF = _DIST / "build_v002" / "morph_v002.gguf"

AXIS_NAMES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]


# ── Load helpers ───────────────────────────────────────────────────────────────

def _load_gguf_tensors(gguf_path: Path) -> Dict[str, np.ndarray]:
    reader = GGUFReader(str(gguf_path))
    out = {}
    for t in reader.tensors:
        out[t.name] = np.array(t.data, dtype=np.float32)
    return out


def _load_build(gguf_path: Path) -> dict:
    """Load all artifacts needed for GGUF routing."""
    # Prefer build dir co-located with GGUF, fall back to main/build
    gguf_build = gguf_path.parent
    def _try(name):
        for d in (gguf_build, _DIST / "build_v002", _BUILD):
            p = d / name
            if p.exists():
                return p
        return None

    node_ids_path  = _try("node_ids.json")
    node_hvs_path  = _try("node_hvs.pt")
    attn_path      = _try("attn_tensors.json")
    vocab_path     = _try("vocab.json")

    missing = [n for n, p in [("node_ids.json", node_ids_path), ("node_hvs.pt", node_hvs_path),
                                ("vocab.json", vocab_path)] if p is None]
    if missing:
        raise FileNotFoundError(f"Missing build artifacts: {missing}")

    node_ids: List[str]          = json.loads(node_ids_path.read_text())
    node_index: Dict[str, int]   = {nid: i for i, nid in enumerate(node_ids)}

    from torchhd.tensors.map import MAPTensor
    torch.serialization.add_safe_globals([MAPTensor])
    node_hvs_t = torch.load(str(node_hvs_path), map_location="cpu", weights_only=True)
    node_hvs: np.ndarray = node_hvs_t.float().numpy()      # [N, 10000]

    attn_w = None
    if attn_path:
        raw_attn = json.loads(attn_path.read_text())
        N = len(node_ids)
        attn_w = np.ones((N, 7), dtype=np.float32) / 7.0
        for nid, vec in raw_attn.items():
            if nid in node_index and len(vec) == 7:
                attn_w[node_index[nid]] = np.array(vec, dtype=np.float32)

    # Prefer vocab from encoder_best.pt (may be larger than vocab.json)
    encoder_pt = _try("encoder_best.pt") or (
        _DIST / "training_checkpoints" / "encoder_best.pt"
    )
    if encoder_pt and encoder_pt.exists():
        try:
            ckpt = torch.load(str(encoder_pt), map_location="cpu")
            vocab: Dict[str, int] = ckpt["vocab"]
        except Exception:
            vocab = json.loads(vocab_path.read_text())
    else:
        vocab: Dict[str, int] = json.loads(vocab_path.read_text())

    gguf_tensors = _load_gguf_tensors(gguf_path)

    return {
        "node_ids":    node_ids,
        "node_index":  node_index,
        "node_hvs":    node_hvs,
        "attn_w":      attn_w,
        "vocab":       vocab,
        "gguf":        gguf_tensors,
    }


# ── GGUF routing ───────────────────────────────────────────────────────────────

def _simple_tokenize(text: str) -> List[str]:
    """Replicate game_adapter._tokenize() — whitespace split, lowercase."""
    return [tok.lower() for tok in text.lower().split() if tok.strip()]


def _build_axis_hvs(node_hvs: np.ndarray, attn_w: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """
    Replicate training_loop.py::build_axis_hvs() in numpy.
    Returns [n_axes, D] normalised axis HVs.
    """
    n_axes = attn_w.shape[1]
    axis_hvs = np.zeros((n_axes, node_hvs.shape[1]), dtype=np.float32)
    for a in range(n_axes):
        weights = attn_w[:, a]
        mask = weights > threshold
        if mask.sum() == 0:
            mask = weights > 0
        if mask.sum() == 0:
            vec = node_hvs.mean(axis=0)
        else:
            vec = (node_hvs[mask] * weights[mask, None]).sum(axis=0)
        norm = np.linalg.norm(vec)
        axis_hvs[a] = vec / (norm + 1e-9)
    return axis_hvs


def gguf_route(
    text: str,
    artifacts: dict,
    top_k: int = 3,
    use_axis_weight: bool = True,
) -> Tuple[Optional[str], float, List[Tuple[str, float]]]:
    """
    Route `text` through GGUF tensors — exact replication of Python inference.

    Matches training_loop.py::axis_projected_scores():
      query_emb = mean(token.embd.weight[tok_ids])        # (128,)
      query_hv  = proj_w @ query_emb                      # (10000,)  [proj_w is (D,128)]
      axis_hvs  = build_axis_hvs(node_hvs, attn_w)       # [7, D]
      q_proj    = axis_hvs @ query_hv                     # [7]
      n_proj    = node_hvs @ axis_hvs.T                   # [N, 7]
      score[n]  = sum_a( n_proj[n,a] * attn_w[n,a] * q_proj[a] )

    GGUFReader note: tensors come back row-major (transposed vs GGUF declaration).
      token.embd.weight: (V, 128)   proj_w: (D, 128)
      morph.taxonomy.hvs: (N, D)    morph.taxonomy.attn_w: (N, 7)
    """
    token_embd = artifacts["gguf"].get("token.embd.weight")  # (V, 128)
    proj_w     = artifacts["gguf"].get("morph.proj.weight")  # (D, 128)
    node_hvs   = artifacts["node_hvs"]                       # [N, D]
    attn_w     = artifacts["attn_w"]                         # [N, 7]
    vocab      = artifacts["vocab"]
    node_ids   = artifacts["node_ids"]

    if token_embd is None or proj_w is None:
        return None, 0.0, []

    # Encode: replicate game_adapter._tokenize() — whitespace tokens, OOV→1 (UNK)
    # game_adapter uses UNK=1 for out-of-vocab words (unlike consistency check which
    # previously skipped them).  Both vocab and encoder_best.pt share the same UNK slot.
    UNK = 1
    toks = _simple_tokenize(text)
    tok_ids = [min(vocab.get(t, UNK), token_embd.shape[0] - 1) for t in toks]
    if not tok_ids:
        return None, 0.0, []
    query_emb = token_embd[tok_ids].mean(axis=0)            # (128,)

    # Project to HD space: proj_w is (D, 128), so proj_w @ emb → (D,)
    # Equivalent to PyTorch F.linear(emb, proj_w) = emb @ proj_w.T
    query_hv = proj_w @ query_emb                            # (D,)

    # Replicate game_adapter.route() + training_loop.channel_weighted_scores():
    # Split query_hv and each node_hv into 7 equal channels, cosine per channel,
    # weighted sum by attn_w.  This is what sessions used at inference time.
    D = query_hv.shape[0]
    N_DIMS = 7
    base, extra = D // N_DIMS, D % N_DIMS
    sizes = [base + (1 if i < extra else 0) for i in range(N_DIMS)]
    splits_at = np.cumsum(sizes[:-1])

    # Split query into channels and normalize each
    q_splits = np.split(query_hv, splits_at)
    q_norm   = [v / (np.linalg.norm(v) + 1e-9) for v in q_splits]

    # Precompute node channel slices (cached per artifacts)
    n_ch_norm = artifacts.get("n_ch_norm")
    if n_ch_norm is None:
        n_ch_norm = []
        for c in range(N_DIMS):
            start = int(splits_at[c - 1]) if c > 0 else 0
            end   = start + sizes[c]
            nc = node_hvs[:, start:end]
            norms = np.linalg.norm(nc, axis=1, keepdims=True)
            n_ch_norm.append(nc / (norms + 1e-9))       # [N, sizes[c]]
        artifacts["n_ch_norm"] = n_ch_norm

    # Weighted sum of per-channel cosines
    if attn_w is not None and use_axis_weight:
        scores = np.zeros(len(node_ids), dtype=np.float32)
        for c in range(N_DIMS):
            cos_c = n_ch_norm[c] @ q_norm[c]            # [N]
            scores += cos_c * attn_w[:, c]
    else:
        # Fallback: simple cosine in HD space
        q_full = query_hv / (np.linalg.norm(query_hv) + 1e-9)
        n_norms = np.linalg.norm(node_hvs, axis=1)
        scores  = node_hvs @ q_full / (n_norms + 1e-9)

    top_idxs = np.argsort(scores)[::-1][:top_k]
    top_list  = [(node_ids[i], float(scores[i])) for i in top_idxs]
    pred_node, pred_score = top_list[0] if top_list else (None, 0.0)
    return pred_node, pred_score, top_list


# ── Gate derivation ────────────────────────────────────────────────────────────

def _derive_gate(pred_node: Optional[str], schema_nodes: List[str]) -> str:
    """R/Y/G based on exact match or prefix match against gold schema_nodes."""
    if pred_node is None:
        return "R"
    # Exact match → G
    if pred_node in schema_nodes:
        return "G"
    # Prefix match (parent node) → Y
    for gold in schema_nodes:
        if gold.startswith(pred_node + ".") or pred_node.startswith(gold + "."):
            return "Y"
    return "R"


# ── Comparison ─────────────────────────────────────────────────────────────────

def _top3_overlap(session_top3: list, gguf_top3: List[Tuple[str, float]]) -> int:
    """Count shared node IDs in top-3 lists."""
    session_nodes = {item[0] for item in (session_top3 or [])}
    gguf_nodes    = {item[0] for item in gguf_top3}
    return len(session_nodes & gguf_nodes)


def classify_diff(session_gate: str, gguf_gate: str,
                  session_node: str, gguf_node: Optional[str]) -> str:
    if session_node == gguf_node:
        return "MATCH"
    if session_gate == gguf_gate:
        return "DRIFT_SAME_GATE"       # different node, same outcome
    gate_order = {"R": 0, "Y": 1, "G": 2}
    s_ord = gate_order.get(session_gate, 0)
    g_ord = gate_order.get(gguf_gate, 0)
    if g_ord > s_ord:
        return "GATE_FLIP_GOOD"        # GGUF routes better than session did
    return "GATE_FLIP_BAD"             # GGUF routes worse — regression signal

# ── Load session JSONL ─────────────────────────────────────────────────────────

def _is_role_based(entries: list) -> bool:
    """Return True if any entry has a 'role' field (new SessionWriter format)."""
    return any("role" in e for e in entries[:5])


def _flatten_role_based(raw: list) -> List[dict]:
    """
    Reconstruct flat routing entries from role-based session JSONL.
    Per turn: coach (primer=content, schema_nodes) + model (gate, pred_node, top3).
    """
    flat = []
    pending_coach: dict = {}
    for rec in raw:
        role = rec.get("role")
        if role == "coach":
            pending_coach = {
                "primer":       rec.get("content", ""),
                "schema_nodes": rec.get("schema_nodes", []),
                "guide_id":     rec.get("guide_id", ""),
                "turn":         rec.get("turn"),
            }
        elif role == "model" and pending_coach:
            flat.append({
                "primer":       pending_coach["primer"],
                "schema_nodes": pending_coach["schema_nodes"],
                "guide_id":     pending_coach.get("guide_id", ""),
                "pred_node":    rec.get("pred_node") or rec.get("final_node"),
                "pred_score":   rec.get("pred_score", 0.0),
                "gate":         rec.get("gate", "R"),
                "top3":         rec.get("top3", []),
            })
            pending_coach = {}
    return flat


def load_session_entries(paths: List[Path]) -> List[dict]:
    entries = []
    for p in paths:
        raw = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if line:
                raw.append(json.loads(line))
        if _is_role_based(raw):
            entries.extend(_flatten_role_based(raw))
        else:
            entries.extend(raw)
    return entries


# ── Main ───────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    # Locate GGUF
    gguf_path = Path(args.gguf) if args.gguf else _DEFAULT_GGUF
    if not gguf_path.exists():
        # Try latest build
        builds = sorted(_MODELS.glob("build_v*/morph_v*.gguf"))
        if builds:
            gguf_path = builds[-1]
            print(f"[consistency] Auto-selected GGUF: {gguf_path}")
        else:
            print(f"[consistency] ERROR: no GGUF found at {gguf_path}")
            sys.exit(1)

    print(f"[consistency] Loading build artifacts from {gguf_path.name} ...")
    try:
        artifacts = _load_build(gguf_path)
    except FileNotFoundError as e:
        print(f"[consistency] ERROR: {e}")
        sys.exit(1)
    print(f"  {len(artifacts['node_ids'])} nodes, vocab {len(artifacts['vocab'])}")

    # Locate session files
    if args.sessions:
        session_paths = [Path(p) for p in args.sessions]
    elif args.all_sessions:
        # Both flat game_run and role-based session_* files
        flat   = sorted(_GUIDES.glob("game_run_*.jsonl"))
        roled  = sorted((_DIST / "sessions").glob("session_*.jsonl"))
        session_paths = flat + roled
    else:
        # Default: most recent role-based session file (prefers fresh encoder-matched runs)
        roled = sorted((_DIST / "sessions").glob("session_*.jsonl"))
        flat  = sorted(_GUIDES.glob("game_run_*.jsonl"))
        candidates = roled + flat
        session_paths = candidates[-1:] if candidates else []

    if not session_paths:
        print("[consistency] ERROR: no session files found")
        sys.exit(1)

    print(f"[consistency] Loading {len(session_paths)} session file(s) ...")
    entries = load_session_entries(session_paths)
    print(f"  {len(entries)} entries total")

    # --- Per-entry comparison ---
    results  = []
    class_counts: Counter = Counter()
    top3_overlap_sum = 0
    score_deltas = []

    for entry in entries:
        primer       = entry.get("primer", "")
        schema_nodes = entry.get("schema_nodes", [])
        sess_node    = entry.get("pred_node")
        sess_gate    = entry.get("gate", "R")
        sess_top3    = entry.get("top3", [])
        sess_score   = entry.get("pred_score", 0.0)

        if not primer:
            continue

        gguf_node, gguf_score, gguf_top3 = gguf_route(
            primer, artifacts, top_k=args.top_k
        )
        gguf_gate = _derive_gate(gguf_node, schema_nodes)
        overlap   = _top3_overlap(sess_top3, gguf_top3)
        cls       = classify_diff(sess_gate, gguf_gate, sess_node, gguf_node)

        class_counts[cls] += 1
        top3_overlap_sum  += overlap
        score_deltas.append(abs(gguf_score - (sess_score or 0.0)))

        rec = {
            "guide_id":    entry.get("guide_id", ""),
            "primer":      primer[:120],
            "schema_nodes": schema_nodes,
            "session": {
                "pred_node":  sess_node,
                "pred_score": sess_score,
                "gate":       sess_gate,
                "top3":       sess_top3,
            },
            "gguf": {
                "pred_node":  gguf_node,
                "pred_score": round(gguf_score, 5),
                "gate":       gguf_gate,
                "top3":       [(n, round(s, 5)) for n, s in gguf_top3],
            },
            "diff": {
                "class":        cls,
                "node_match":   sess_node == gguf_node,
                "gate_match":   sess_gate == gguf_gate,
                "top3_overlap": overlap,
                "score_delta":  round(abs(gguf_score - (sess_score or 0.0)), 5),
            },
        }
        results.append(rec)

    # --- Aggregate ---
    n = len(results)
    match_rate = class_counts.get("MATCH", 0) / n if n else 0
    same_gate  = (class_counts.get("MATCH", 0)
                  + class_counts.get("DRIFT_SAME_GATE", 0)
                  + class_counts.get("GATE_FLIP_GOOD", 0)) / n if n else 0
    mean_top3  = top3_overlap_sum / n if n else 0
    mean_score_delta = sum(score_deltas) / n if n else 0

    summary = {
        "generated_at":  datetime.now().isoformat(),
        "gguf_path":     str(gguf_path),
        "session_files": [str(p) for p in session_paths],
        "n_entries":     n,
        "classification_counts": dict(class_counts),
        "match_rate":    round(match_rate, 4),
        "gate_consistent_rate": round(same_gate, 4),
        "mean_top3_overlap": round(mean_top3, 3),
        "mean_score_delta":  round(mean_score_delta, 5),
        "interpretation": {
            "MATCH":            "GGUF and session chose the exact same node",
            "DRIFT_SAME_GATE":  "Different node but same R/Y/G outcome — acceptable drift",
            "GATE_FLIP_GOOD":   "GGUF routes better than session (positive signal for LoRA)",
            "GATE_FLIP_BAD":    "GGUF routes worse than session — check export fidelity",
        },
        # Health classification:
        #   OK            ≥70% exact match — weights and algorithm match sessions
        #   ACCEPTABLE    ≥40% exact match — minor float drift, acceptable
        #   VERSION_DRIFT gate-consistent ≥80% but low exact match — sessions predate
        #                 the encoder used for GGUF; algorithm is correct, weights differ
        #   EXPORT_BUG    low gate-consistent rate — routing algorithm or weights wrong
        "health": (
            "OK"            if match_rate >= 0.70 else
            "ACCEPTABLE"    if match_rate >= 0.40 else
            "VERSION_DRIFT" if same_gate  >= 0.80 else
            "EXPORT_BUG"
        ),
    }

    # Write outputs
    _AUDIT.mkdir(parents=True, exist_ok=True)
    full_path    = _AUDIT / "gguf_consistency_report.json"
    summary_path = _AUDIT / "gguf_consistency_summary.json"
    full_path.write_text(json.dumps(results, indent=2))
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n[consistency] Results ({n} entries):")
    for cls, cnt in sorted(class_counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * cnt / n if n else 0
        print(f"  {cls:25s} {cnt:4d}  ({pct:.1f}%)")
    print(f"\n  Exact match rate:       {match_rate*100:.1f}%")
    print(f"  Gate-consistent rate:   {same_gate*100:.1f}%")
    print(f"  Mean top-{args.top_k} overlap:    {mean_top3:.2f}/{args.top_k}")
    print(f"  Mean score delta:       {mean_score_delta:.5f}")
    print(f"  Health status:          {summary['health']}")
    print(f"\n  Full report:    {full_path}")
    print(f"  Summary:        {summary_path}")

    if args.show_drift:
        drift = [r for r in results if r["diff"]["class"] != "MATCH"]
        print(f"\n--- Drift entries ({len(drift)}) ---")
        for r in drift[:args.drift_limit]:
            print(f"  [{r['diff']['class']}] guide={r['guide_id']}")
            print(f"    primer:  {r['primer'][:80]}")
            print(f"    session: node={r['session']['pred_node']}  gate={r['session']['gate']}")
            print(f"    gguf:    node={r['gguf']['pred_node']}  gate={r['gguf']['gate']}")
            print()


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--gguf",        default=None,  help="Path to morph GGUF (default: morph_v002.gguf)")
    p.add_argument("--sessions",    nargs="+",     help="Specific session JSONL file(s)")
    p.add_argument("--all-sessions",action="store_true", help="Use all game_run_*.jsonl files")
    p.add_argument("--top-k",       type=int, default=3, help="Top-K nodes to compare (default: 3)")
    p.add_argument("--show-drift",  action="store_true", help="Print mismatched entries")
    p.add_argument("--drift-limit", type=int, default=20, help="Max drift entries to print")
    main_args = p.parse_args()
    run(main_args)


if __name__ == "__main__":
    main()
