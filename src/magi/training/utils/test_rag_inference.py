#!/usr/bin/env python3
"""
test_rag_inference.py — End-to-end RAG-style verification harness.

Validates the full Morph pipeline:
  1. Model loading (TaxonomyGPT checkpoint)
  2. Gap analysis (axis coverage per query)
  3. Taxonomy retrieval (alias_map → node HVs)
  4. RAG-formatted inference (<think> + query)
  5. MoE routing verification (per-axis attribution)
  6. Audit trace (gap_analyzer coverage report)

Usage:
  python tools/test_rag_inference.py
  python tools/test_rag_inference.py --checkpoint main/dist/training_checkpoints/model_best.pt
  python tools/test_rag_inference.py --verbose
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent

sys.path.insert(0, str(_REPO / "main" / "src"))
sys.path.insert(0, str(_REPO / "tools"))

from taxonomy_gpt import TaxonomyGPT
from substrate_encoder import build_taxonomy_vocab

# ── Paths ─────────────────────────────────────────────────────────────────────
CKPT_PATH = _REPO / "main" / "dist" / "training_checkpoints" / "model_best.pt"
HVS_PATH  = _REPO / "main" / "dist" / "baseline_v001" / "node_hvs.pt"
BUILD_DIR = _REPO / "main" / "build"
NODE_TABLE_PATH = BUILD_DIR / "node_table.json"
ALIAS_MAP_PATH  = BUILD_DIR / "alias_map.json"

AXIS_NAMES = ["WHAT", "WHERE", "WHEN", "WHY", "WHO", "HOW", "WHICH"]

# ── Probe queries (axis-labeled) ──────────────────────────────────────────────
PROBE_QUERIES = {
    "WHAT": [
        "what is biology",
        "what is energy",
        "what is evolution",
        "what is a cell",
        "what is an organism",
    ],
    "HOW": [
        "how does a system work",
        "how does energy transfer",
        "how does a cell divide",
        "how does evolution occur",
        "how does the process function",
    ],
    "WHY": [
        "why does energy matter",
        "why is biology important",
        "why does gravity exist",
        "why do organisms adapt",
        "why does evolution happen",
    ],
    "WHERE": [
        "where is biology studied",
        "where does energy come from",
        "where are cells found",
        "where does evolution occur",
        "where is physics applied",
    ],
    "MIXED": [
        "what is biology and how does it work",
        "what is energy and why does it matter",
        "how does a cell function and where is it found",
    ],
}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(ckpt_path: Path, verbose: bool = False) -> Tuple[TaxonomyGPT, Dict, Dict]:
    """Load TaxonomyGPT checkpoint, return (model, vocab, inv_vocab)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # Load node HVs
    node_hvs = torch.load(str(HVS_PATH), map_location="cpu", weights_only=False)
    if hasattr(node_hvs, 'float'):
        node_hvs = node_hvs.float()
    node_hvs = torch.nn.functional.normalize(node_hvs, dim=-1)

    # Get config from checkpoint
    use_moe = ckpt.get("use_moe_ffn", False)
    moe_layers = ckpt.get("moe_layers", 2)
    moe_hidden = ckpt.get("moe_hidden_dim", 128)

    model = TaxonomyGPT(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt.get("embed_dim", 64),
        hidden_dim=ckpt.get("hidden_dim", 256),
        n_layers=ckpt.get("n_layers", 3),
        n_heads=ckpt.get("n_heads", 4),
        max_seq_len=ckpt.get("max_seq_len", 64),
        node_hvs=node_hvs,
        dropout=0.1,
        node_table_path=NODE_TABLE_PATH,
        alias_map_path=ALIAS_MAP_PATH,
        use_attribute_gating=True,
        use_moe_ffn=use_moe,
        moe_layers=moe_layers,
        moe_hidden_dim=moe_hidden,
        num_experts_per_tok=2,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    vocab = ckpt.get("vocab")
    if vocab is None:
        vocab = build_taxonomy_vocab(str(BUILD_DIR))
    inv_vocab = {v: k for k, v in vocab.items()}
    model.set_vocab_mapping(inv_vocab)

    if verbose:
        params = sum(p.numel() for p in model.parameters())
        print(f"  Model: {params:,} params, vocab={len(vocab)}")
        print(f"  MoE: {use_moe}, layers={moe_layers}/{ckpt.get('n_layers', 3)}")
        print(f"  Checkpoint epoch: {ckpt.get('epoch', '?')}, loss: {ckpt.get('best_loss', '?'):.4f}")

    return model, vocab, inv_vocab


# ── Taxonomy retrieval ────────────────────────────────────────────────────────

def load_alias_map() -> Dict[str, str]:
    """Load alias_map: {word: node_id}."""
    if ALIAS_MAP_PATH.exists():
        return json.loads(ALIAS_MAP_PATH.read_text())
    return {}


def load_node_table() -> Dict:
    """Load node_table."""
    if NODE_TABLE_PATH.exists():
        raw = json.loads(NODE_TABLE_PATH.read_text())
        if isinstance(raw, dict):
            return raw
        return {n.get("node_id", str(i)): n for i, n in enumerate(raw)}
    return {}


def retrieve_taxonomy_nodes(
    query: str,
    alias_map: Dict[str, str],
    node_table: Dict,
    top_k: int = 3,
) -> List[Dict]:
    """
    Retrieve top-k taxonomy nodes relevant to a query.

    Strategy:
      1. Extract key terms from query
      2. Match against alias_map (word → node_id)
      3. Look up node metadata from node_table
      4. Return top-k nodes ranked by term frequency
    """
    import re

    # Extract key terms (skip function words)
    function_words = {
        'a', 'an', 'the', 'and', 'or', 'but', 'not', 'no', 'is', 'are',
        'was', 'were', 'be', 'been', 'am', 'have', 'has', 'had', 'do',
        'does', 'did', 'what', 'why', 'where', 'when', 'who', 'how', 'which',
        'in', 'on', 'at', 'for', 'from', 'with', 'by', 'about', 'of', 'to',
        'it', 'its', 'this', 'that', 'these', 'those', 'i', 'you', 'he',
        'she', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your',
    }
    terms = [t for t in re.findall(r'[a-z]+', query.lower())
             if t not in function_words and len(t) > 1]

    # Match terms against alias_map
    matched_nodes = {}  # node_id → match_count
    for term in terms:
        if term in alias_map:
            node_id = alias_map[term]
            matched_nodes[node_id] = matched_nodes.get(node_id, 0) + 1
        else:
            # Try partial match
            for alias_word, node_id in alias_map.items():
                if term in alias_word or alias_word in term:
                    matched_nodes[node_id] = matched_nodes.get(node_id, 0) + 0.5

    # Rank by match count
    ranked = sorted(matched_nodes.items(), key=lambda x: -x[1])[:top_k]

    # Build result with node metadata
    results = []
    for node_id, score in ranked:
        entry = {"node_id": node_id, "score": score}
        if node_id in node_table:
            node = node_table[node_id]
            entry["name"] = node.get("name", node_id)
            entry["compartment"] = node.get("brain_compartment", "")
            entry["flag"] = node.get("flag", "")
        else:
            entry["name"] = node_id
            entry["compartment"] = ""
            entry["flag"] = ""
        results.append(entry)

    return results


# ── Gap analysis integration ──────────────────────────────────────────────────

def run_gap_analysis(query: str) -> Dict:
    """Run gap_analyzer on query, return axis coverage."""
    try:
        from gap_analyzer import GapAnalyzer
        analyzer = GapAnalyzer()
        results = analyzer.analyze_text([query])
        axis_coverage = analyzer.get_axis_coverage()
        return {
            "axis_coverage": axis_coverage,
            "patterns_matched": len(results.get("matches", [])),
            "categories": list(results.get("categories", {}).keys()),
        }
    except Exception as e:
        return {
            "axis_coverage": {},
            "patterns_matched": 0,
            "categories": [],
            "error": str(e),
        }


# ── Inference with <think> blocks ─────────────────────────────────────────────

def format_think_block(retrieved_nodes: List[Dict]) -> str:
    """Format retrieved taxonomy nodes as a <think> block."""
    if not retrieved_nodes:
        return "<think>no taxonomy nodes retrieved</think>"

    lines = ["<think>"]
    for node in retrieved_nodes:
        lines.append(
            f"  node {node['node_id']}: {node['name']} "
            f"[{node.get('compartment', '')}] "
            f"relevance={node['score']:.1f}"
        )
    lines.append("</think>")
    return "\n".join(lines)


def run_inference(
    model: TaxonomyGPT,
    vocab: Dict[str, int],
    inv_vocab: Dict[int, str],
    prompt: str,
    max_new_tokens: int = 20,
) -> Tuple[str, Dict]:
    """
    Run model inference and collect routing metrics.

    Returns (generated_text, metrics_dict).
    """
    import re

    # Tokenize
    tokens = re.findall(r'[a-z]+', prompt.lower())
    token_ids = [vocab.get(t, vocab.get('<unk>', 1)) for t in tokens]
    input_tensor = torch.tensor([token_ids], dtype=torch.long)

    with torch.no_grad():
        logits, metrics, moe_loss = model(
            input_tensor,
            return_attention=True,
            return_moe_loss=True,
        )

        # Get axis attribution
        axis_attr = metrics.get("axis_attribution", torch.zeros(7))
        if hasattr(axis_attr, 'tolist'):
            axis_attr = axis_attr.tolist()

        # Generate tokens (greedy)
        generated = []
        curr = input_tensor
        for _ in range(max_new_tokens):
            logits, _, _ = model(curr, return_attention=False, return_moe_loss=False)
            next_token = logits[0, -1].argmax(dim=-1, keepdim=True).unsqueeze(0)
            generated.append(next_token.item())
            curr = torch.cat([curr, next_token], dim=1)

        gen_text = ' '.join([inv_vocab.get(tid, '<unk>') for tid in generated])

    metrics_dict = {
        "axis_attribution": {
            ax: float(axis_attr[i]) if i < len(axis_attr) else 0.0
            for i, ax in enumerate(AXIS_NAMES)
        },
        "moe_loss": float(moe_loss) if hasattr(moe_loss, 'item') else 0.0,
        "generated_tokens": len(generated),
        "generated_text": gen_text,
        "unk_count": sum(1 for tid in generated if inv_vocab.get(tid, '<unk>') == '<unk>'),
    }

    return gen_text, metrics_dict


# ── Main test harness ─────────────────────────────────────────────────────────

def run_all_tests(verbose: bool = False) -> Dict:
    """Run full RAG verification pipeline."""
    results = {
        "model_loaded": False,
        "retrieval_tests": 0,
        "retrieval_success": 0,
        "axis_tests": 0,
        "axis_passes": 0,
        "per_axis_results": {},
        "oov_rates": {},
        "errors": [],
    }

    # ── 1. Load model ────────────────────────────────────────────────────────
    print("=" * 60)
    print("  RAG Verification Harness")
    print("=" * 60)

    try:
        print("\n[1/4] Loading model...")
        model, vocab, inv_vocab = load_model(CKPT_PATH, verbose=True)
        results["model_loaded"] = True
    except FileNotFoundError as e:
        print(f"  ERROR: {e}")
        print("  Run training first to produce a checkpoint.")
        results["errors"].append(str(e))
        return results
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        results["errors"].append(str(e))
        return results

    # ── 2. Load taxonomy data ────────────────────────────────────────────────
    print("\n[2/4] Loading taxonomy data...")
    alias_map = load_alias_map()
    node_table = load_node_table()
    print(f"  alias_map: {len(alias_map)} entries")
    print(f"  node_table: {len(node_table)} nodes")

    # ── 3. Test retrieval + inference per axis ───────────────────────────────
    print("\n[3/4] Running RAG inference tests...")

    for axis_group, queries in PROBE_QUERIES.items():
        print(f"\n─── {axis_group} probes ───")

        axis_correct = 0
        axis_total = 0
        oov_counts = []

        for query in queries:
            # Step A: Retrieve taxonomy nodes
            retrieved = retrieve_taxonomy_nodes(query, alias_map, node_table, top_k=3)
            results["retrieval_tests"] += 1
            if retrieved:
                results["retrieval_success"] += 1

            # Step B: Format <think> block
            think_block = format_think_block(retrieved)
            prompt = f"{think_block}\n{query}"

            # Step C: Run inference with routing metrics
            gen_text, metrics = run_inference(model, vocab, inv_vocab, prompt)

            # Step D: Check axis routing
            axis_attr = metrics["axis_attribution"]
            dominant_axis = max(axis_attr, key=axis_attr.get)
            expected_axis = axis_group if axis_group != "MIXED" else "WHAT"

            pass_test = (dominant_axis == expected_axis)
            if axis_group == "MIXED":
                # MIXED: expect WHAT dominant + HOW present
                pass_test = (dominant_axis == "WHAT" and axis_attr.get("HOW", 0) > 0.02)

            if pass_test:
                axis_correct += 1
                results["axis_passes"] += 1
            axis_total += 1
            results["axis_tests"] += 1

            # Track OOV
            unk_rate = metrics["unk_count"] / max(metrics["generated_tokens"], 1)
            oov_counts.append(unk_rate)

            status = "✓" if pass_test else "✗"
            if verbose:
                top3 = sorted(axis_attr.items(), key=lambda x: -x[1])[:3]
                print(f"  {status} [{dominant_axis}] {query[:50]:<50s}")
                print(f"    routing: {' '.join(f'{a}:{v:.3f}' for a,v in top3)}")
                if retrieved:
                    print(f"    retrieval: {retrieved[0]['node_id']} {retrieved[0]['name']}")
                print(f"    gen: {gen_text[:60]}...")

        avg_oov = sum(oov_counts) / max(len(oov_counts), 1) if oov_counts else 0
        acc = axis_correct / max(axis_total, 1)
        results["per_axis_results"][axis_group] = {
            "accuracy": acc,
            "correct": axis_correct,
            "total": axis_total,
            "avg_oov_rate": avg_oov,
        }
        print(f"  {axis_group}: {axis_correct}/{axis_total} correct ({acc:.0%}), "
              f"avg OOV rate: {avg_oov:.1%}")

    # ── 4. Gap analysis audit ────────────────────────────────────────────────
    print("\n[4/4] Running gap analysis audit...")
    try:
        gap_results = run_gap_analysis("what is biology and how does it work")
        if gap_results.get("patterns_matched", 0) > 0:
            print(f"  gap_analyzer: {gap_results['patterns_matched']} patterns matched")
            print(f"  categories: {', '.join(gap_results['categories'][:5])}...")
            if gap_results.get("axis_coverage"):
                print(f"  axis coverage: {gap_results['axis_coverage']}")
            results["gap_analysis_ok"] = True
        else:
            print(f"  gap_analyzer: 0 patterns matched (may need debug)")
            results["gap_analysis_ok"] = False
    except Exception as e:
        print(f"  gap_analyzer error: {e}")
        results["gap_analysis_ok"] = False
        results["errors"].append(f"gap_analyzer: {e}")

    return results


def print_summary(results: Dict):
    """Print final verification summary."""
    print("\n" + "=" * 60)
    print("  VERIFICATION SUMMARY")
    print("=" * 60)

    if not results["model_loaded"]:
        print("  ✗ Model not loaded — cannot verify")
        return

    checks = []

    # Check 1: Model loads
    checks.append(("Model loads", results["model_loaded"]))

    # Check 2: Retrieval works
    ret_ok = results["retrieval_success"] > 0
    checks.append((f"Taxonomy retrieval ({results['retrieval_success']}/{results['retrieval_tests']})",
                   ret_ok))

    # Check 3: Per-axis routing
    axis_total = results["axis_passes"]
    axis_tests = results["axis_tests"]
    axis_acc = axis_total / max(axis_tests, 1)
    checks.append((f"MoE axis routing ({axis_total}/{axis_tests} correct, {axis_acc:.0%})",
                   axis_acc >= 0.5))

    # Check 4: OOV rate
    oov_rates = [r["avg_oov_rate"] for r in results["per_axis_results"].values()]
    avg_oov = sum(oov_rates) / max(len(oov_rates), 1) if oov_rates else 1.0
    checks.append((f"Generated OOV rate ({avg_oov:.1%})", avg_oov < 0.6))

    # Check 5: Gap analysis
    gap_ok = results.get("gap_analysis_ok", False)
    checks.append(("Gap analysis audit", gap_ok))

    # Print checks
    all_pass = True
    for label, passed in checks:
        status = "✓" if passed else "✗"
        if not passed:
            all_pass = False
        print(f"  {status} {label}")

    # Per-axis breakdown
    print(f"\n  Per-axis accuracy:")
    for axis in ["WHAT", "HOW", "WHY", "WHERE", "MIXED"]:
        r = results["per_axis_results"].get(axis, {})
        if r:
            print(f"    {axis:<8s}: {r['correct']}/{r['total']} ({r['accuracy']:.0%}) "
                  f"OOV={r['avg_oov_rate']:.1%}")

    print(f"\n  Overall: {'✓ ALL CHECKS PASS' if all_pass else '✗ Some checks failed'}")
    if results["errors"]:
        print(f"  Errors: {len(results['errors'])}")
        for e in results["errors"]:
            print(f"    - {e}")

    return all_pass


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="RAG-style verification harness for Morph model"
    )
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH,
                        help=f"Path to model checkpoint (default: {CKPT_PATH})")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Show detailed per-query results")
    args = parser.parse_args()

    CKPT_PATH = args.checkpoint

    results = run_all_tests(verbose=args.verbose)
    all_pass = print_summary(results)

    sys.exit(0 if all_pass else 1)
