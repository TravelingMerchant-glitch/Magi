#!/usr/bin/env python3
"""
image_inference_bridge.py — Image → env_signal → OmegaStateRuntime → CollapseState

Bridge: sprite_ingest.build_env_signal  →  OmegaStateRuntime.route  →  CollapseState dict

Usage (standalone):
    python3 -m tools.visual.image_inference_bridge --image path/to/sprite.png
    python3 -m tools.visual.image_inference_bridge --image path/to/sprite.png --verbose

Importable:
    from tools.visual.image_inference_bridge import run_image_inference
    result = run_image_inference("path/to/sprite.png")
"""

import json
import sys
from pathlib import Path

# ── Repo root for relative imports ────────────────────────────────────────────
_HERE     = Path(__file__).parent                      # tools/visual/
_REPO     = _HERE.parent.parent                        # repo root
_RUNTIME  = _REPO / "tools" / "3d_generation" / "omega_state_runtime.py"
_TAXONOMY = _REPO / "Data" / "profiles" / "json" / "uni_router_taxonomy.json"


def _build_env_signal_for_image(image_path: str) -> dict:
    """
    Load sprite_ingest and build env_signal for a single image.
    Returns the env_signal dict with a 'domain_burst' key in each frame.
    Raises ImportError if PIL/numpy unavailable (handled by caller).
    """
    img  = Path(image_path)
    cat  = img.parent.name   # infer category from parent dir name

    sys.path.insert(0, str(_REPO))
    from tools.visual.sprite_ingest import build_env_signal, extract_domain_burst
    env_sig = build_env_signal(sprite_paths=[img], category=cat)
    return env_sig


def _env_signal_to_gguf_result(env_sig: dict) -> dict:
    """
    Convert env_signal to a gguf_result-compatible dict that OmegaStateRuntime.route()
    accepts as its gguf_result parameter.

    env_signal frame carries 'domain_burst' = {domain: float} for 8 domains.
    This maps to domain_probs expected by the runtime.
    """
    frames = env_sig.get("frames", [])
    if not frames:
        return {}

    # Aggregate domain_burst across all frames (max per domain)
    merged: dict = {}
    for frame in frames:
        burst = frame.get("domain_burst", {})
        for domain, val in burst.items():
            merged[domain] = max(merged.get(domain, 0.0), val)

    if not merged:
        return {}

    # Normalise to sum=1 for proper probability distribution
    total = sum(merged.values()) or 1.0
    domain_probs = {d: round(v / total, 6) for d, v in merged.items()}

    ranked = sorted(domain_probs.items(), key=lambda x: x[1], reverse=True)
    top_d, top_p = ranked[0]

    # gate signal from first frame
    gate = frames[0].get("gate_signal", "Y")

    return {
        "top_domain":       top_d,
        "top_prob":         top_p,
        "domain_probs":     dict(ranked),
        "matched_patterns": [],
        "source":           f"sprite_ingest:{env_sig.get('env_id', 'unknown')}",
        "sr": {
            "gate": gate,
            "sr":   f"sprite_ingest|top={top_d}|top_p={top_p:.3f}",
        },
        "_env_signal": env_sig,   # preserve for downstream inspection
    }


def _stub_collapse(env_sig: dict, reason: str) -> dict:
    """
    Graceful fallback: return env_signal structure without running the full cycle.
    Clearly labelled as a stub so callers know the cycle was not run.
    """
    frames   = env_sig.get("frames", [])
    burst    = frames[0].get("domain_burst", {}) if frames else {}
    top_d    = max(burst, key=burst.get) if burst else "unknown"
    top_p    = burst.get(top_d, 0.0)

    return {
        "_stub":           True,
        "_stub_reason":    reason,
        "env_signal":      env_sig,
        "domain_burst":    burst,
        "top_domain":      top_d,
        "top_prob":        round(top_p, 4),
        "PSD":             [top_d] if top_p >= 0.5 else [],
        "PTSD_ARRAY":      {d: round(1.0 - v, 4) for d, v in burst.items() if v < 0.2},
        "lambda_count":    0,
        "tau":             0.0,
        "collapse_ran":    False,
        "message": (
            f"OmegaStateRuntime cycle skipped ({reason}). "
            "env_signal and domain_burst are valid. Install missing deps to run full cycle."
        ),
    }


def run_image_inference(image_path: str, taxonomy_path: str = None) -> dict:
    """
    image → env_signal → OmegaStateRuntime → CollapseState dict

    Parameters
    ----------
    image_path    : Path to the input image (PNG recommended; any PIL-readable format).
    taxonomy_path : Optional override for the CDALS taxonomy JSON path.
                    Defaults to <repo_root>/Data/profiles/json/uni_router_taxonomy.json.

    Returns
    -------
    dict  — CollapseState serialized via dataclasses.asdict(), or a stub dict if
            heavy deps (PIL, numpy) are missing or the runtime canonical JSON is absent.
            Stub dicts carry `_stub: True` and `_stub_reason: str`.
    """
    # ── Step 1: build env_signal from image ───────────────────────────────────
    try:
        env_sig = _build_env_signal_for_image(image_path)
    except ImportError as exc:
        # PIL or numpy missing — return stub with plain path info
        return _stub_collapse(
            env_sig={"frames": [], "env_id": Path(image_path).stem,
                     "source": "sprite_ingest", "category": "unknown"},
            reason=f"sprite_ingest import failed: {exc}",
        )
    except FileNotFoundError as exc:
        return {"_stub": True, "_stub_reason": str(exc), "collapse_ran": False}
    except Exception as exc:
        return {"_stub": True, "_stub_reason": f"env_signal build error: {exc}", "collapse_ran": False}

    # ── Step 2: convert env_signal → gguf_result ──────────────────────────────
    gguf_result = _env_signal_to_gguf_result(env_sig)
    if not gguf_result:
        return _stub_collapse(env_sig, reason="env_signal produced no domain_burst")

    # ── Step 3: load OmegaStateRuntime ────────────────────────────────────────
    try:
        sys.path.insert(0, str(_REPO / "tools" / "3d_generation"))
        from omega_state_runtime import OmegaStateRuntime
        from dataclasses import asdict
        from pathlib import Path as _Path

        # Resolve state path
        canonical = (
            _Path(taxonomy_path) if taxonomy_path
            else _REPO / "tools" / "3d_generation" / "Geometric_manifestation" / "omega_state_canonical.json"
        )
        rt = OmegaStateRuntime(state_path=canonical, verbose=False)
    except FileNotFoundError as exc:
        return _stub_collapse(env_sig, reason=f"omega_state_canonical.json not found: {exc}")
    except ImportError as exc:
        return _stub_collapse(env_sig, reason=f"OmegaStateRuntime import failed: {exc}")
    except Exception as exc:
        return _stub_collapse(env_sig, reason=f"OmegaStateRuntime init error: {exc}")

    # ── Step 4: run inference cycle ───────────────────────────────────────────
    try:
        # Pass both the image-derived gguf_result (domain_probs) and the
        # env_signal gate_signal as text hint so probe_taxonomy enriches it.
        env_id  = env_sig.get("env_id", "")
        cs      = rt.route(text=env_id, gguf_result=gguf_result)
        result  = asdict(cs)
        result["collapse_ran"]   = True
        result["_env_signal"]    = env_sig
        result["_gguf_source"]   = gguf_result.get("source", "sprite_ingest")
        result["_image_path"]    = str(image_path)
        return result
    except Exception as exc:
        # Runtime raised — return stub + env_signal so caller still has domain info
        stub = _stub_collapse(env_sig, reason=f"OmegaStateRuntime.route() error: {exc}")
        stub["_gguf_result"] = gguf_result
        return stub


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="image → env_signal → OmegaStateRuntime → CollapseState")
    ap.add_argument("--image", required=True, help="Path to input image")
    ap.add_argument("--taxonomy", default=None,
                    help="Override taxonomy path (omega_state_canonical.json)")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="Pretty-print summary instead of raw JSON")
    args = ap.parse_args()

    result = run_image_inference(args.image, taxonomy_path=args.taxonomy)

    if args.verbose:
        stub = result.get("_stub", False)
        ran  = result.get("collapse_ran", False)
        print(f"\n── Image Inference {'(STUB)' if stub else '(FULL CYCLE)'} ──")
        print(f"  image        : {args.image}")
        if stub:
            print(f"  stub_reason  : {result.get('_stub_reason', '?')}")
        print(f"  top_domain   : {result.get('top_domain', result.get('domain_qa', {}).keys())}")
        if not stub:
            psd  = result.get("PSD", [])
            ptsd = result.get("PTSD_ARRAY", {})
            print(f"  PSD          : {psd}")
            print(f"  PTSD (top 5) : { {k: round(v,3) for k, v in list(ptsd.items())[:5]} }")
            print(f"  lambda       : {result.get('lambda_count', 0)}")
            print(f"  tau          : {result.get('tau', 0.0)}")
            nav = result.get("sig_bus_nav", [])
            print(f"  sig_bus_nav  : {len(nav)} active paths")
            vac = result.get("vis_act_proj_checklist", {})
            print(f"  visual_lock  : {vac.get('visual_lock', '?')}")
            print(f"  action_ready : {vac.get('action_ready', '?')}")
            spawn = result.get("new_spawn_designations", {})
            print(f"  spawn_trigger: {spawn.get('spawn_trigger', '?')}")
        burst = result.get("domain_burst", {})
        if burst:
            print(f"\n  Domain Burst:")
            for d, v in sorted(burst.items(), key=lambda x: -x[1]):
                bar = "█" * int(v * 20)
                print(f"    {d:<20} {bar} {v:.3f}")
    else:
        # Remove large nested env_signal from JSON output by default
        out = {k: v for k, v in result.items() if k != "_env_signal"}
        print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
