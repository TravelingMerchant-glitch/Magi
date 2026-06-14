"""
CLI entry points for MAGI training and evaluation.

Scripts defined in pyproject.toml [project.scripts]:
    magi-train  → train_with_curriculum:main
    magi-eval   → eval_interrogative:main

Usage:
    python -m magi.scripts.train_with_curriculum --config_name tiny --max_steps 100
    magi-train --config_name small --data_path data/train.jsonl
"""

# Scripts are standalone modules imported by the CLI, not via package-level imports.
__all__ = ["train_with_curriculum", "eval_interrogative"]
