# Colab CLI — Post-Mortem (2026-06-15)

**8 attempts, ~90 minutes, no completed training run.**

## What actually happened

The agent correctly understood the CLI's architecture (persistent sessions, file
upload, incremental environment setup) but overcomplicated everything because it
missed two key commands: `colab install` and `colab download`.

Instead it tried to do package installation and file retrieval inside `colab exec`
calls — fighting websocket timeouts on pip installs (2+ min), tar archive extraction,
and training runs (5–10 min). The kernel websocket drops on long-running commands;
that's expected behavior, not a tool bug.

## Attempt log

| # | Method | Result | Real cause |
|---|--------|--------|------------|
| 1 | `colab exec --file setup.sh` | `SyntaxError` | `--file` expects Python, not bash |
| 2 | `colab exec --file setup.py --timeout 300` | Websocket drop during pip install | pip inside exec; should have used `colab install` |
| 3 | `colab run --gpu T4 test.py` | Worked | Correct usage |
| 4 | tar → upload → extract → `pip install -e .` in exec | `ModuleNotFoundError: magi.model.output` | `--exclude='output'` matched `model/output/` subdirectory |
| 5 | Re-archive, upload, extract, install | `ModuleNotFoundError: magi.model.modeling_hum_gpt` | Old extract at `/content/Magi/` shadowed new `/content/` |
| 6 | Clean `/content/Magi`, absolute paths | Imports worked, training started | — |
| 7 | Training running in exec | Websocket drop at ~9 min | Long `sp.run()` in kernel; should have used shorter exec calls or `colab run` |
| 8 | Session check | Session pruned, disk gone | Ephemeral disk; should have used `colab download` or Drive mount |

## Root cause

The agent reinvented `colab install` and `colab download` inside `colab exec`
calls. The CLI already had commands for both. The websocket drops and session
timeouts were symptoms of using the wrong channel for long-running work — not
signs the tool was immature.

## Correct approach

```bash
colab new -s magi-train --gpu T4
colab install -s magi-train -e .          # not pip inside exec
colab upload -s magi-train src/ /content/src/
colab upload -s magi-train data/ /content/data/
colab exec -s magi-train -f train.py      # short exec calls, kernel state persists
colab download -s magi-train /content/output/checkpoints ./output/
colab stop -s magi-train
```

Or one-shot: `colab run --gpu T4 --timeout 900 train.py` (self-contained script).

The notebook (`notebooks/magi_v3_colab_training.ipynb`) remains simpler for
interactive use — Drive mount for persistence, browser connection doesn't drop.
