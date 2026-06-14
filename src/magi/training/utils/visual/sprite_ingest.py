#!/usr/bin/env python3
"""
morph/render/sprite_ingest.py — Sprite → Domain Burst → Env Signal
====================================================================

Converts sprite PNG files to morph env_signal frames and pattern DB entries.
Uses pixel statistics mapped against geometry_composition.json visual signatures
to attribute domain meaning to game assets — no training required.

Output:
  env_signals/{sprite_name}_env.json  — env_signal frames for world_model.py
  patterns_resolved.json entries      — KNOWLEDGE_ENTRY + VERB_FUNCTION_MAP
                                        (same schema as LIB --ingest-script output)

Usage:
  python3 -m morph.render.sprite_ingest \\
      --sprite images/enemies/skeleton.png \\
      --output-dir entities/env_signals/ \\
      --merge-to-queen

  python3 -m morph.render.sprite_ingest \\
      --sprite-dir images/enemies/ \\
      --category enemies \\
      --output-dir entities/env_signals/

Plan: GWM-001  (sorted-spinning-scott.md)
Task: R04 #18
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

try:
    from PIL import Image
    import numpy as np
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

# ── Paths ─────────────────────────────────────────────────────────────────────

HERE         = Path(__file__).parent.parent.parent   # morph/render/ → morph/ → repo root
GEO_COMP     = HERE / "config" / "geometry_composition.json"
RESOLVED_DB  = HERE / "data" / "queen" / "patterns_resolved.json"
QUEEN_DB     = HERE / "data" / "queen" / "patterns_omega_main.json"
ENV_DIR      = HERE / "entities" / "env_signals"

# ── Domain constants ──────────────────────────────────────────────────────────

DOMAIN_8 = [
    "Biology", "Chemistry", "Physics", "Mathematics",
    "Economics", "Computer Science", "Philosophy", "History",
]

# Category → default domain hint (prior that biases feature weighting)
CATEGORY_PRIOR = {
    "enemies":   {"Physics": 0.6, "Biology": 0.5, "History": 0.3},
    "tilesets":  {"Physics": 0.5, "Mathematics": 0.5, "Chemistry": 0.3},
    "npcs":      {"Philosophy": 0.4, "Economics": 0.4, "Biology": 0.3},
    "loot":      {"Economics": 0.6, "Chemistry": 0.4},
    "menus":     {"Economics": 0.5, "Computer Science": 0.6},
    "avatar":    {"Biology": 0.5, "Philosophy": 0.4},
    "powers":    {"Physics": 0.6, "Chemistry": 0.5, "Philosophy": 0.4},
    "portraits": {"Philosophy": 0.5, "History": 0.4, "Biology": 0.3},
    "icons":     {"Computer Science": 0.5, "Mathematics": 0.4, "Economics": 0.3},
    "cutscenes": {"History": 0.6, "Philosophy": 0.5},
}


# ── Pixel feature extractors ──────────────────────────────────────────────────

def _load_rgba(img_path: Path) -> "np.ndarray | None":
    """Load PNG as RGBA numpy array (H, W, 4). Returns None on failure."""
    if not _PIL_AVAILABLE:
        return None
    try:
        img = Image.open(str(img_path)).convert("RGBA")
        return np.array(img, dtype=np.uint8)
    except Exception as e:
        print(f"  [sprite_ingest] WARN: could not load {img_path.name}: {e}", file=sys.stderr)
        return None


def _opaque_mask(rgba: "np.ndarray") -> "np.ndarray":
    """Boolean mask of pixels with alpha > 25 (10%)."""
    return rgba[:, :, 3] > 25


def _edge_density(gray: "np.ndarray") -> float:
    """
    Fraction of opaque pixels that are edges (gradient magnitude > threshold).
    High → Physics (force/direction) or Chemistry (angular bond edges).
    """
    gy = np.diff(gray.astype(float), axis=0)
    gx = np.diff(gray.astype(float), axis=1)
    # Pad to original size
    gy = np.pad(gy, ((0, 1), (0, 0)))
    gx = np.pad(gx, ((0, 0), (0, 1)))
    mag = np.sqrt(gy ** 2 + gx ** 2)
    return float(np.mean(mag > 20.0))


def _edge_direction_variance(gray: "np.ndarray") -> float:
    """
    Variance of gradient direction angles. High → directional/Physics (arrows).
    Low → uniform/Chemistry (symmetric polygon edges).
    """
    gy = np.diff(gray.astype(float), axis=0)
    gx = np.diff(gray.astype(float), axis=1)
    gy = np.pad(gy, ((0, 1), (0, 0)))
    gx = np.pad(gx, ((0, 0), (0, 1)))
    mag = np.sqrt(gy ** 2 + gx ** 2)
    strong = mag > 15.0
    if strong.sum() < 5:
        return 0.0
    angles = np.arctan2(gy[strong], gx[strong])
    return float(np.var(angles) / (np.pi ** 2))   # normalise to [0, 1]


def _grid_regularity(gray: "np.ndarray") -> float:
    """
    Autocorrelation at lag-1 — regular grid score. High → Mathematics / CS.
    """
    small = gray[::4, ::4].astype(float)
    if small.shape[1] < 4:
        return 0.0
    row = small.ravel()
    if len(row) < 4:
        return 0.0
    # Guard against constant arrays (std=0 → corrcoef NaN)
    if np.std(row) < 1e-6:
        return 0.0
    corr_mat = np.corrcoef(row[:-1], row[1:])
    if np.isnan(corr_mat[0, 1]):
        return 0.0
    return max(0.0, float(corr_mat[0, 1]))


def _contour_smoothness(gray: "np.ndarray") -> float:
    """
    Low second-derivative (Laplacian) = smooth contours → Biology.
    """
    gy2 = np.diff(gray.astype(float), axis=0, n=2)
    gx2 = np.diff(gray.astype(float), axis=1, n=2)
    curvature = float(np.mean(np.abs(gy2)) + np.mean(np.abs(gx2)))
    return float(1.0 / (1.0 + curvature / 80.0))


def _color_features(rgba: "np.ndarray") -> dict:
    """
    Extract per-channel mean and derived features from opaque pixels.
    Returns: greenness, warmth, saturation, blue_dominance.
    """
    mask = _opaque_mask(rgba)
    if mask.sum() < 10:
        return {"greenness": 0.0, "warmth": 0.0, "saturation": 0.0, "blue_dom": 0.0}
    r = rgba[:, :, 0][mask].astype(float) / 255.0
    g = rgba[:, :, 1][mask].astype(float) / 255.0
    b = rgba[:, :, 2][mask].astype(float) / 255.0
    rm, gm, bm = float(r.mean()), float(g.mean()), float(b.mean())
    saturation = float(max(rm, gm, bm) - min(rm, gm, bm))
    return {
        "greenness":  max(0.0, gm - 0.5 * (rm + bm)),
        "warmth":     max(0.0, rm - 0.5 * (gm + bm)),
        "saturation": saturation,
        "blue_dom":   max(0.0, bm - 0.5 * (rm + gm)),
    }


def _color_quantization(rgba: "np.ndarray") -> float:
    """
    Fraction of unique 32-bucket color bins / 50 — inverted.
    High quantization (few unique colors) → Economics (UI bars, resource blocks).
    """
    mask = _opaque_mask(rgba)
    if mask.sum() < 10:
        return 0.0
    pixels = rgba[mask, :3] // 32
    unique = len({tuple(p) for p in pixels.tolist()})
    return float(max(0.0, 1.0 - unique / 50.0))


def _spatial_entropy(gray: "np.ndarray") -> float:
    """
    Shannon entropy of 8-bin intensity histogram. High → CS (complex routing).
    """
    hist, _ = np.histogram(gray.ravel(), bins=8, range=(0, 256))
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    entropy = float(-np.sum(p * np.log2(p))) / 3.0   # normalise by log2(8)
    return min(1.0, entropy)


def _radial_symmetry(gray: "np.ndarray") -> float:
    """
    Correlation between original and 90° rotation → Philosophy / Astronomy.
    """
    h, w = gray.shape
    size = min(h, w, 64)
    if size < 4:
        return 0.0
    small = gray[:size, :size].astype(float)
    rot = np.rot90(small)
    v = small.ravel()
    r = rot.ravel()
    corr = float(np.corrcoef(v, r)[0, 1])
    return max(0.0, corr)


def _horizontal_stratification(gray: "np.ndarray") -> float:
    """
    Row-mean variance / total variance. High horizontal layering → History.
    """
    row_var = float(np.var(gray.mean(axis=1)))
    col_var = float(np.var(gray.mean(axis=0)))
    total = row_var + col_var
    if total < 1.0:
        return 0.0
    return float(row_var / total)


# ── Domain burst computation ──────────────────────────────────────────────────

def extract_domain_burst(
    img_path: Path,
    category: str = "",
    prior_weight: float = 0.25,
) -> dict:
    """
    Compute domain_burst dict from pixel features of one sprite PNG.

    Returns {domain: float} for all 8 domains. Values in [0, 1].
    category hint applies a category_prior blend (prior_weight fraction).
    """
    rgba = _load_rgba(img_path)
    if rgba is None:
        # Fallback: flat distribution
        return {d: round(1.0 / len(DOMAIN_8), 3) for d in DOMAIN_8}

    # Isolate opaque region
    mask = _opaque_mask(rgba)
    gray = np.dot(rgba[:, :, :3], [0.299, 0.587, 0.114]).astype(float)
    # Mask gray — background pixels set to 128 (neutral)
    gray[~mask] = 128.0

    # ── Extract features ──────────────────────────────────────────────────────
    edge   = _edge_density(gray)
    edir   = _edge_direction_variance(gray)
    grid   = _grid_regularity(gray)
    smooth = _contour_smoothness(gray)
    colf   = _color_features(rgba)
    quant  = _color_quantization(rgba)
    entrop = _spatial_entropy(gray.astype(np.uint8))
    rsym   = _radial_symmetry(gray.astype(np.uint8))
    hstrat = _horizontal_stratification(gray.astype(np.uint8))

    # ── Map features → domain scores ─────────────────────────────────────────
    #
    # Each formula derived from geometry_composition.json visual signatures:
    #   Biology    → smooth contours + green/organic colour
    #   Chemistry  → angular edges + radial symmetry + cool/blue tones
    #   Physics    → high edge density + directional variance
    #   Mathematics→ grid regularity + low entropy (precision structure)
    #   Economics  → high colour quantization + horizontal layers
    #   CS         → spatial entropy + moderate edge + grid
    #   Philosophy → radial symmetry + saturation contrast (recursive pattern)
    #   History    → horizontal stratification + warm colours (temporal layers)

    scores = {
        "Biology":          round(min(1.0, 0.5 * smooth + 0.3 * colf["greenness"] + 0.2 * (1.0 - edge)), 3),
        "Chemistry":        round(min(1.0, 0.4 * edge + 0.3 * rsym + 0.3 * colf["blue_dom"]), 3),
        "Physics":          round(min(1.0, 0.55 * edge + 0.45 * edir), 3),
        "Mathematics":      round(min(1.0, 0.6 * grid + 0.4 * (1.0 - entrop)), 3),
        "Economics":        round(min(1.0, 0.5 * quant + 0.3 * hstrat + 0.2 * (1.0 - smooth)), 3),
        "Computer Science": round(min(1.0, 0.45 * entrop + 0.35 * grid + 0.2 * edge), 3),
        "Philosophy":       round(min(1.0, 0.5 * rsym + 0.3 * colf["saturation"] + 0.2 * (1.0 - grid)), 3),
        "History":          round(min(1.0, 0.55 * hstrat + 0.3 * colf["warmth"] + 0.15 * (1.0 - edge)), 3),
    }

    # ── Blend with category prior ─────────────────────────────────────────────
    prior = CATEGORY_PRIOR.get(category, {})
    if prior and prior_weight > 0.0:
        env_w = 1.0 - prior_weight
        for d in DOMAIN_8:
            scores[d] = round(env_w * scores[d] + prior_weight * prior.get(d, 0.0), 3)

    # ── Normalise to max=1.0 ──────────────────────────────────────────────────
    mx = max(scores.values()) or 1.0
    if mx < 1.0:
        # Scale up so top domain reaches 1.0 (matches env_signal convention)
        scale = 1.0 / mx
        scores = {d: round(min(1.0, v * scale), 3) for d, v in scores.items()}

    return scores


# ── Gate signal from burst ────────────────────────────────────────────────────

def _burst_to_gate(burst: dict) -> str:
    """
    Infer gate_signal from domain distribution.
    High variance (clear dominant) → ENF (enforcement — clear attribution).
    Low variance (uniform) → TCH (teaching — ambiguous sprite).
    """
    vals = list(burst.values())
    top = max(vals)
    if top >= 0.8:
        return "ENF"
    if top >= 0.6:
        return "TCH"
    return "PSD"


# ── Env signal frame builder ──────────────────────────────────────────────────

def build_env_signal_frame(
    sprite_path: Path,
    domain_burst: dict,
    category: str,
    frame_idx: int = 0,
) -> dict:
    """Build one env_signal frame dict from a sprite file + domain_burst."""
    top_domain = max(domain_burst, key=domain_burst.get)
    gate       = _burst_to_gate(domain_burst)

    return {
        "t":            frame_idx,
        "env_id":       f"sprite_{category}_{sprite_path.stem}",
        "chamber_name": f"sprite_{category}",
        "gate_signal":  gate,
        "signal_weight": round(domain_burst[top_domain], 3),
        "domain_burst": domain_burst,
        "who":   {"entity_id": sprite_path.stem, "category": category},
        "what":  {"verb_phrase": f"observe {category} sprite", "action_key": "sprite_observe"},
        "where": {"zone_key": category, "terrain_key": "game_world"},
        "when":  {"condition_keys": ["game_frame", "sprite_present"]},
        "why":   {"triggers": [{"condition_key": "domain_attribution", "observed_value": top_domain}]},
        "how":   {"source": "sprite_ingest", "sprite_file": sprite_path.name},
    }


def build_env_signal(
    sprite_paths: list,
    category: str,
    prior_weight: float = 0.25,
) -> dict:
    """
    Build complete env_signal JSON for one or more sprites.
    Multiple sprites in the same dir → multi-frame env_signal sequence.
    """
    frames = []
    for i, sp in enumerate(sprite_paths):
        burst = extract_domain_burst(sp, category=category, prior_weight=prior_weight)
        frame = build_env_signal_frame(sp, burst, category, frame_idx=i)
        frames.append(frame)

    first = sprite_paths[0] if sprite_paths else Path("sprite")
    env_id = f"sprite_{category}_{first.stem}" if len(sprite_paths) == 1 else f"sprite_{category}_batch"

    return {
        "env_id":   env_id,
        "source":   "sprite_ingest",
        "category": category,
        "loop":     True,
        "frames":   frames,
    }


# ── Pattern DB entries ────────────────────────────────────────────────────────

def build_pattern_entries(sprite_path: Path, domain_burst: dict, category: str) -> dict:
    """
    Build KNOWLEDGE_ENTRY + VERB_FUNCTION_MAP patterns for one sprite.
    Mirrors LIB --ingest-script output schema.
    """
    stem      = sprite_path.stem
    top_dom   = max(domain_burst, key=domain_burst.get)
    ts        = int(time.time())

    def _sha(s: str) -> str:
        return hashlib.sha1(s.encode()).hexdigest()[:20]

    ke_content = (
        f"sprite:{category}:{stem} — dominant domain {top_dom} "
        f"(burst={domain_burst[top_dom]:.3f}). "
        f"Category={category}. Visual signature: {top_dom} primary attribution."
    )
    ke_pid = "si_ke_" + _sha(f"{category}_{stem}")

    vfm_content = (
        f"render_sprite {stem} → domain_burst {top_dom}"
    )
    vfm_pid = "si_vfm_" + _sha(f"render_{category}_{stem}")

    return {
        ke_pid: {
            "pattern_id":       ke_pid,
            "pattern_type":     "KNOWLEDGE_ENTRY",
            "content":          ke_content,
            "occurrence_count": 1,
            "content_hash":     _sha(ke_content),
            "metadata": {
                "domain":       top_dom,
                "source":       f"sprite_ingest:{category}",
                "sprite_file":  sprite_path.name,
                "category":     category,
                "domain_burst": domain_burst,
                "ts":           ts,
            },
        },
        vfm_pid: {
            "pattern_id":       vfm_pid,
            "pattern_type":     "VERB_FUNCTION_MAP",
            "content":          vfm_content,
            "occurrence_count": 1,
            "content_hash":     _sha(vfm_content),
            "metadata": {
                "domain":          top_dom,
                "source":          f"sprite_ingest:{category}",
                "native_function": f"sprite_ingest.extract_domain_burst('{sprite_path.name}')",
                "designation":     "sprite_observe",
                "trust_weight":    round(domain_burst[top_dom] * 0.85, 3),
                "domain_burst":    domain_burst,
                "sprite_file":     sprite_path.name,
                "category":        category,
                "call_chain": [
                    {
                        "function":     "extract_domain_burst",
                        "args":         {"sprite": sprite_path.name, "category": category},
                        "source":       "sprite_ingest",
                        "domain_weight": round(domain_burst[top_dom], 3),
                    }
                ],
                "ts": ts,
            },
        },
    }


def merge_patterns_to_resolved(entries: dict, db_path: Path = RESOLVED_DB) -> int:
    """Merge pattern entries into patterns_resolved.json. Returns count added."""
    resolved = {}
    if db_path.exists():
        try:
            resolved = json.loads(db_path.read_text())
        except Exception:
            resolved = {}

    added = 0
    for pid, pat in entries.items():
        if pid not in resolved:
            resolved[pid] = pat
            added += 1
        else:
            resolved[pid]["occurrence_count"] = resolved[pid].get("occurrence_count", 1) + 1

    if added > 0:
        db_path.write_text(json.dumps(resolved, separators=(",", ":")))
    return added


def merge_patterns_to_queen(entries: dict, db_path: Path = QUEEN_DB) -> int:
    """Merge entries into queen DB (patterns_omega_main.json). Returns count added."""
    if not db_path.exists():
        print(f"  [sprite_ingest] queen DB not found: {db_path}", file=sys.stderr)
        return 0
    try:
        queen = json.loads(db_path.read_text())
    except Exception as e:
        print(f"  [sprite_ingest] queen DB read error: {e}", file=sys.stderr)
        return 0

    added = 0
    for pid, pat in entries.items():
        if pid not in queen:
            queen[pid] = pat
            added += 1
        else:
            queen[pid]["occurrence_count"] = queen[pid].get("occurrence_count", 1) + 1

    if added > 0:
        db_path.write_text(json.dumps(queen, separators=(",", ":")))
    return added


# ── CLI ────────────────────────────────────────────────────────────────────────

def _infer_category(sprite_path: Path) -> str:
    """Guess category from parent dir name."""
    parent = sprite_path.parent.name
    return parent if parent in CATEGORY_PRIOR else "unknown"


def main():
    if not _PIL_AVAILABLE:
        print("[ERROR] PIL (Pillow) not available. Install: pip install Pillow", file=sys.stderr)
        sys.exit(1)

    ap = argparse.ArgumentParser(
        description="sprite_ingest.py — PNG sprite → domain burst → env_signal + pattern entries",
    )
    ap.add_argument("--sprite",      default=None, metavar="PATH",
                    help="Single PNG sprite to ingest")
    ap.add_argument("--sprite-dir",  default=None, metavar="DIR",
                    help="Directory of PNG sprites (batch)")
    ap.add_argument("--category",    default=None,
                    help="Sprite category (enemies/tilesets/npcs/…). Auto-detected from parent dir.")
    ap.add_argument("--prior-weight", type=float, default=0.25,
                    help="Category prior blend weight (0–1). Default 0.25.")
    ap.add_argument("--output-dir",  default=str(ENV_DIR), metavar="DIR",
                    help=f"Output directory for env_signal JSON. Default: {ENV_DIR}")
    ap.add_argument("--merge-to-queen", action="store_true",
                    help="Also merge pattern entries into queen DB (patterns_omega_main.json)")
    ap.add_argument("--dry-run",     action="store_true",
                    help="Parse + compute domain_burst but do not write any files")
    ap.add_argument("--verbose",     action="store_true")
    args = ap.parse_args()

    if not args.sprite and not args.sprite_dir:
        ap.print_help()
        sys.exit(1)

    output_dir = Path(args.output_dir)

    # ── Collect sprite paths ──────────────────────────────────────────────────
    sprite_paths = []
    if args.sprite:
        p = Path(args.sprite)
        if not p.exists():
            print(f"[ERROR] Sprite not found: {p}", file=sys.stderr)
            sys.exit(1)
        sprite_paths.append(p)
    elif args.sprite_dir:
        d = Path(args.sprite_dir)
        if not d.is_dir():
            print(f"[ERROR] Sprite dir not found: {d}", file=sys.stderr)
            sys.exit(1)
        sprite_paths = sorted(d.glob("*.png"))
        if not sprite_paths:
            print(f"[WARN] No PNG files in {d}", file=sys.stderr)
            sys.exit(0)

    # ── Process ───────────────────────────────────────────────────────────────
    total_frames = 0
    total_patterns = 0
    total_queen = 0
    all_entries = {}  # accumulate all pattern entries for one-shot queen merge

    for sp in sprite_paths:
        category = args.category or _infer_category(sp)
        burst    = extract_domain_burst(sp, category=category, prior_weight=args.prior_weight)
        frame    = build_env_signal_frame(sp, burst, category, frame_idx=0)
        entries  = build_pattern_entries(sp, burst, category)
        top      = max(burst, key=burst.get)

        if args.verbose or len(sprite_paths) == 1:
            print(f"  {sp.name:<30}  top={top:<20}  {burst[top]:.3f}  gate={frame['gate_signal']}")
            if args.verbose:
                for d, v in sorted(burst.items(), key=lambda x: -x[1]):
                    bar = "█" * int(v * 20)
                    print(f"    {d:<20} {v:.3f}  {bar}")

        if not args.dry_run:
            # Write env_signal
            env_signal = build_env_signal([sp], category, prior_weight=args.prior_weight)
            out_path   = output_dir / f"sprite_{category}_{sp.stem}_env.json"
            output_dir.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(env_signal, indent=2))
            total_frames += 1

            # Merge to resolved DB (per-sprite — resolved DB is small)
            added = merge_patterns_to_resolved(entries)
            total_patterns += added

            # Accumulate for batch queen merge
            if args.merge_to_queen:
                all_entries.update(entries)

    # ── One-shot queen merge (read+write once regardless of sprite count) ─────
    if not args.dry_run and args.merge_to_queen and all_entries:
        total_queen = merge_patterns_to_queen(all_entries)

    # ── Batch summary ─────────────────────────────────────────────────────────
    mode = "[DRY RUN]" if args.dry_run else ""
    print(f"\n[sprite_ingest] {mode} {len(sprite_paths)} sprites processed.")
    if not args.dry_run:
        print(f"  env_signal files written: {total_frames} → {output_dir}/")
        print(f"  pattern entries added:    {total_patterns} → {RESOLVED_DB.name}")
        if args.merge_to_queen:
            print(f"  queen DB entries added:   {total_queen} → {QUEEN_DB.name}")


if __name__ == "__main__":
    main()
