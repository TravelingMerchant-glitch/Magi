"""
tools/pixel_ngram_extractor.py
================================
Extracts pixel cluster n-grams from paired compositor + Diamond dream frames.

For each timestep t:
  entity_frame_t  = compositor frame (what entity looks like composited)
  diamond_frame_t = Diamond's dreamed output at t
  entity_state_t  = {entity_id, anim_state, position, direction} from episode env_signal
  grade_t         = A/B/C/D/F from Diamond probe log
  domain_t        = dominant domain from probe log

For each entity in entity_state_t:
  - Crop pixel region from entity_frame_t at entity's canvas position
  - Extract corresponding region from diamond_frame_t
  - Measure pixel cluster stats (edge, entropy, luminance, std, sat)
  - Build n-gram: (entity_id, anim_state, input_stats, output_stats, domain, grade)

Output: data/visual_ngram_atlas.json
  {
    entity_id: {
      anim_state: [
        {
          input_pixel_stats:  {edge, entropy, luminance, std, sat},
          output_pixel_stats: {edge, entropy, luminance, std, sat},
          domain:             "Philosophy",
          grade:              "B",
          breakout_analog:    "wall_permeability_state",
          frame_count:        N,
          mean_input_score:   float,
          mean_output_score:  float,
        }
      ]
    }
  }

Usage:
  python3 tools/pixel_ngram_extractor.py \\
    --entity ghost \\
    --compositor-frames outputs/frames/ep_ghost/ \\
    --diamond-frames   outputs/frames/diamond_ghost_v2/ \\
    --episode-env      entities/env_signals/episode_dungeon_ghost_{ts}.json \\
    --probe-log        kin/snapshots/diamond_runs/probe_log_{ts}.jsonl

  python3 tools/pixel_ngram_extractor.py --entity bat --auto
"""

import argparse
import json
import math
import numpy as np
from pathlib import Path
from collections import defaultdict

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

HERE      = Path(__file__).parent.parent
ATLAS_OUT = HERE / "data" / "visual_ngram_atlas.json"

# Crop radius around entity position (canvas pixels, before 64×64 downscale)
# Canvas is 128×128, entity positions are in that space
CROP_RADIUS = 12   # 24×24 crop around entity center

# Entity → expected dominant domain (from behavioral mapping)
ENTITY_DOMAIN_PRIOR = {
    "ghost":        "Philosophy",
    "ghostdup":     "Philosophy",
    "dshadow":      "Philosophy",
    "bat":          "Physics",
    "firebat":      "Physics",
    "venombat":     "Physics",
    "archer":       "Computer Science",
    "caster":       "Computer Science",
    "skeleton":     "History",
    "skeletonknight":"History",
    "skeletonmage": "History",
    "bomb":         "Chemistry",
    "firebomb":     "Chemistry",
    "slime":        "Biology",
    "beetle":       "Biology",
    "knight":       "Mathematics",
    "combat_dummy": "Mathematics",
}

# Entity → Breakout physics analog (from entity_behavior_atlas)
ENTITY_BREAKOUT_ANALOG = {
    "ghost":    "wall_permeability_state",
    "bat":      "ball_freeform_trajectory",
    "archer":   "ball_launch_event",
    "skeleton": "entity_terminal_state",
    "bomb":     "collision_area_effect",
    "knight":   "paddle_deflection_geometry",
    "slime":    "entity_regeneration_cycle",
}


def _pixel_stats(arr: np.ndarray) -> dict:
    """
    Compute pixel cluster statistics from an RGB or grayscale array.
    Returns: {edge, entropy, luminance, std, sat}
    All values normalised to [0, 1].
    """
    if arr.ndim == 3:
        gray = arr.mean(axis=2)
    else:
        gray = arr.astype(float)

    H, W = gray.shape
    # Edge density
    edge = float(
        np.mean(np.abs(np.diff(gray, axis=1))) +
        np.mean(np.abs(np.diff(gray, axis=0)))
    ) / (255.0 * 2)

    # Entropy
    hist, _ = np.histogram(gray.flatten().astype(np.uint8), bins=16, range=(0,256))
    hn = hist / (hist.sum() + 1e-9)
    entropy = -float(np.sum(hn * np.log2(hn + 1e-9))) / 4.0

    # Mean luminance
    luminance = float(np.mean(gray)) / 255.0

    # Std (texture richness)
    std = float(np.std(gray)) / 128.0

    # Saturation (if RGB)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]
        sat = float(np.mean(np.max([r,g,b], axis=0) - np.min([r,g,b], axis=0))) / 255.0
    else:
        sat = 0.0

    return {
        "edge":      round(edge,      4),
        "entropy":   round(entropy,   4),
        "luminance": round(luminance, 4),
        "std":       round(std,       4),
        "sat":       round(sat,       4),
    }


def _crop_entity_region(frame_arr: np.ndarray, pos_x: float, pos_y: float,
                         radius: int, canvas_size: int = 128,
                         diamond_size: int = 64) -> np.ndarray:
    """
    Crop a region around the entity position.
    Positions are in canvas (128×128) space; frames may be 64×64 (Diamond) or 128×128 (compositor).
    """
    H, W = frame_arr.shape[:2]
    # Scale position to frame size
    scale = H / canvas_size
    cx = int(pos_x * scale)
    cy = int(pos_y * scale)
    r  = max(2, int(radius * scale))

    x0 = max(0, cx - r);  x1 = min(W, cx + r)
    y0 = max(0, cy - r);  y1 = min(H, cy + r)

    if x1 <= x0 or y1 <= y0:
        return np.zeros((r*2, r*2, frame_arr.shape[2] if frame_arr.ndim==3 else 1), dtype=np.uint8)
    return frame_arr[y0:y1, x0:x1]


def _grade_from_score(score: float) -> str:
    if score >= 0.85: return "A"
    if score >= 0.70: return "B"
    if score >= 0.55: return "C"
    if score >= 0.40: return "D"
    return "F"


def extract_ngrams(
    entity_id: str,
    compositor_frames_dir: Path,
    diamond_frames_dir: Path,
    episode_env_path: Path,
    probe_log_path: Path,
) -> dict:
    """
    Extract pixel n-grams for one entity across all timesteps.
    Returns {anim_state: [ngram_entry, ...]}
    """
    if not HAS_PIL:
        print("[EXTRACTOR] PIL not available — cannot load frames")
        return {}

    # Load episode env_signal (entity positions + states per frame)
    env = json.loads(episode_env_path.read_text())
    env_frames = env.get("frames", [])
    if not env_frames:
        print(f"[EXTRACTOR] No frames in {episode_env_path.name}")
        return {}

    # Load probe log (domain + grade per Diamond step)
    probe_entries = [json.loads(l) for l in probe_log_path.read_text().splitlines()]

    # Load frame files
    comp_files    = sorted(compositor_frames_dir.glob("frame_*.png"))
    diamond_files = sorted(diamond_frames_dir.glob("frame_*.png"))

    n_frames = min(len(comp_files), len(diamond_files), len(env_frames), len(probe_entries))
    print(f"[EXTRACTOR] {entity_id}: {n_frames} paired frames available")

    by_state = defaultdict(list)

    for t in range(n_frames):
        # Load frames
        try:
            comp_arr    = np.array(Image.open(comp_files[t]).convert("RGB"))
            diamond_arr = np.array(Image.open(diamond_files[t]).convert("RGB"))
        except Exception as e:
            print(f"  [t={t}] frame load error: {e}")
            continue

        # Find entity state at this timestep
        entity_states = env_frames[t].get("entity_states", [])
        entity_state  = next((s for s in entity_states if s.get("entity_id") == entity_id), None)
        if entity_state is None:
            continue

        anim_state = entity_state.get("anim_state", "unknown")
        pos        = entity_state.get("position", [64, 64])
        pos_x, pos_y = float(pos[0]), float(pos[1])

        # Get domain + score from probe log
        probe    = probe_entries[t]
        domain   = probe.get("domain", "?")
        score    = probe.get("mean_score", 0.5)
        grade    = _grade_from_score(score)
        burst    = probe.get("burst", {})

        # Extract pixel clusters at entity position
        comp_crop    = _crop_entity_region(comp_arr,    pos_x, pos_y, CROP_RADIUS, canvas_size=128)
        diamond_crop = _crop_entity_region(diamond_arr, pos_x, pos_y, CROP_RADIUS, canvas_size=128)

        if comp_crop.size == 0 or diamond_crop.size == 0:
            continue

        input_stats  = _pixel_stats(comp_crop)
        output_stats = _pixel_stats(diamond_crop)

        # Entity domain prior — what domain SHOULD this entity activate
        expected_domain = ENTITY_DOMAIN_PRIOR.get(entity_id, "Physics")
        domain_match    = domain == expected_domain

        by_state[anim_state].append({
            "t":                 t,
            "domain":            domain,
            "expected_domain":   expected_domain,
            "domain_match":      domain_match,
            "grade":             grade,
            "score":             round(score, 4),
            "anim_state":        anim_state,
            "position":          [round(pos_x, 1), round(pos_y, 1)],
            "input_pixel_stats": input_stats,
            "output_pixel_stats":output_stats,
            "domain_burst":      burst,
            "breakout_analog":   ENTITY_BREAKOUT_ANALOG.get(entity_id, "unknown"),
        })

    # Aggregate per animation state
    aggregated = {}
    for state, entries in by_state.items():
        ab_entries = [e for e in entries if e["grade"] in ("A","B")]
        cd_entries = [e for e in entries if e["grade"] in ("C","D")]
        domain_match_rate = sum(1 for e in entries if e["domain_match"]) / len(entries) if entries else 0

        # Mean pixel stats for A/B frames (high confidence entity expression)
        def mean_stats(elist):
            if not elist: return {}
            keys = list(elist[0]["input_pixel_stats"].keys())
            return {k: round(sum(e["input_pixel_stats"][k] for e in elist)/len(elist), 4) for k in keys}

        def mean_out_stats(elist):
            if not elist: return {}
            keys = list(elist[0]["output_pixel_stats"].keys())
            return {k: round(sum(e["output_pixel_stats"][k] for e in elist)/len(elist), 4) for k in keys}

        aggregated[state] = {
            "frame_count":          len(entries),
            "ab_frame_count":       len(ab_entries),
            "domain_match_rate":    round(domain_match_rate, 3),
            "expected_domain":      ENTITY_DOMAIN_PRIOR.get(entity_id, "?"),
            "breakout_analog":      ENTITY_BREAKOUT_ANALOG.get(entity_id, "unknown"),
            "mean_input_stats_ab":  mean_stats(ab_entries),
            "mean_output_stats_ab": mean_out_stats(ab_entries),
            "mean_input_stats_cd":  mean_stats(cd_entries),
            "mean_output_stats_cd": mean_out_stats(cd_entries),
            "grade_dist":           {g: sum(1 for e in entries if e["grade"]==g) for g in "ABCDF"},
            "raw_entries":          entries[:5],  # sample only to keep file small
        }

        print(f"  [{state:>8}] {len(entries):>3} frames  A/B:{len(ab_entries)}  "
              f"domain_match:{domain_match_rate:.0%}  "
              f"expected={ENTITY_DOMAIN_PRIOR.get(entity_id,'?')}")

    return aggregated


def build_full_atlas(entity_runs: list) -> dict:
    """
    Build complete visual_ngram_atlas from multiple entity runs.
    entity_runs: [{entity_id, compositor_dir, diamond_dir, episode_env, probe_log}]
    """
    atlas = {}
    for run in entity_runs:
        eid = run["entity_id"]
        print(f"\n[EXTRACTOR] Processing entity: {eid}")
        result = extract_ngrams(
            entity_id            = eid,
            compositor_frames_dir = Path(run["compositor_dir"]),
            diamond_frames_dir    = Path(run["diamond_dir"]),
            episode_env_path      = Path(run["episode_env"]),
            probe_log_path        = Path(run["probe_log"]),
        )
        atlas[eid] = result

    ATLAS_OUT.parent.mkdir(parents=True, exist_ok=True)
    ATLAS_OUT.write_text(json.dumps(atlas, indent=2))
    print(f"\n[EXTRACTOR] Atlas written → {ATLAS_OUT}")
    return atlas


def _auto_find(entity_id: str) -> dict:
    """Auto-locate the most recent files for an entity."""
    frames_base = HERE / "outputs" / "frames"
    env_base    = HERE / "entities" / "env_signals"
    logs_base   = HERE / "kin" / "snapshots" / "diamond_runs"

    # Compositor frames
    comp_dir = frames_base / f"ep_{entity_id}"
    if not comp_dir.exists():
        raise FileNotFoundError(f"Compositor frames not found: {comp_dir}")

    # Diamond dream frames
    diamond_dir = frames_base / f"diamond_{entity_id}_v2"
    if not diamond_dir.exists():
        diamond_dir = frames_base / f"diamond_{entity_id}"
    if not diamond_dir.exists():
        raise FileNotFoundError(f"Diamond frames not found: diamond_{entity_id}_v2 or diamond_{entity_id}")

    # Episode env_signal
    env_sigs = sorted(env_base.glob(f"episode_dungeon_{entity_id}_*.json"), reverse=True)
    if not env_sigs:
        raise FileNotFoundError(f"Episode env_signal not found for {entity_id}")
    env_sig = env_sigs[0]

    # Probe log — find by timestamp proximity to env_signal
    env_ts = env_sig.stem.split("_")[-1]  # last part = ts
    all_logs = sorted(logs_base.glob("probe_log_*.jsonl"), reverse=True)
    if not all_logs:
        raise FileNotFoundError("No probe logs found")
    probe_log = all_logs[0]  # most recent

    print(f"  compositor : {comp_dir.name} ({len(list(comp_dir.glob('*.png')))} frames)")
    print(f"  diamond    : {diamond_dir.name} ({len(list(diamond_dir.glob('*.png')))} frames)")
    print(f"  env_signal : {env_sig.name}")
    print(f"  probe_log  : {probe_log.name}")

    return {
        "entity_id":       entity_id,
        "compositor_dir":  str(comp_dir),
        "diamond_dir":     str(diamond_dir),
        "episode_env":     str(env_sig),
        "probe_log":       str(probe_log),
    }


def main():
    ap = argparse.ArgumentParser(description="Extract pixel n-grams from entity episode frames")
    ap.add_argument("--entity",            help="Entity ID (e.g. ghost, bat)")
    ap.add_argument("--compositor-frames", help="Path to compositor PNG frames dir")
    ap.add_argument("--diamond-frames",    help="Path to Diamond dream PNG frames dir")
    ap.add_argument("--episode-env",       help="Path to episode env_signal JSON")
    ap.add_argument("--probe-log",         help="Path to Diamond probe log JSONL")
    ap.add_argument("--auto",              action="store_true",
                    help="Auto-locate files for --entity (uses most recent)")
    ap.add_argument("--all-entities",      action="store_true",
                    help="Process all entities with auto-located files")
    args = ap.parse_args()

    if args.all_entities:
        entities = [d.name[3:] for d in (HERE/"outputs/frames").glob("ep_*") if d.is_dir()]
        print(f"[EXTRACTOR] Auto-processing entities: {entities}")
        runs = []
        for eid in entities:
            try:
                runs.append(_auto_find(eid))
            except FileNotFoundError as e:
                print(f"  SKIP {eid}: {e}")
        if runs:
            build_full_atlas(runs)
    elif args.auto and args.entity:
        run = _auto_find(args.entity)
        atlas = {args.entity: extract_ngrams(
            entity_id            = run["entity_id"],
            compositor_frames_dir = Path(run["compositor_dir"]),
            diamond_frames_dir    = Path(run["diamond_dir"]),
            episode_env_path      = Path(run["episode_env"]),
            probe_log_path        = Path(run["probe_log"]),
        )}
        # Merge into existing atlas if present
        if ATLAS_OUT.exists():
            existing = json.loads(ATLAS_OUT.read_text())
            existing.update(atlas)
            atlas = existing
        ATLAS_OUT.parent.mkdir(parents=True, exist_ok=True)
        ATLAS_OUT.write_text(json.dumps(atlas, indent=2))
        print(f"[EXTRACTOR] Atlas updated → {ATLAS_OUT}")
    elif args.entity and args.compositor_frames and args.diamond_frames and args.episode_env and args.probe_log:
        result = extract_ngrams(
            entity_id            = args.entity,
            compositor_frames_dir = Path(args.compositor_frames),
            diamond_frames_dir    = Path(args.diamond_frames),
            episode_env_path      = Path(args.episode_env),
            probe_log_path        = Path(args.probe_log),
        )
        atlas = {args.entity: result}
        if ATLAS_OUT.exists():
            existing = json.loads(ATLAS_OUT.read_text())
            existing.update(atlas)
            atlas = existing
        ATLAS_OUT.write_text(json.dumps(atlas, indent=2))
        print(f"[EXTRACTOR] Atlas updated → {ATLAS_OUT}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
