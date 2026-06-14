# Colab CLI — GPU Training

The `google-colab-cli` v0.5.11 is a real, working tool. It provisions Colab VMs,
executes code, syncs files, and installs packages — all from the terminal.

## Correct pattern (per upstream docs)

```bash
colab new -s magi-train --gpu T4
colab install -s magi-train -e .        # install the package
colab upload -s magi-train src/ /content/src/
colab upload -s magi-train data/ /content/data/
colab exec -s magi-train -f train.py    # -f reads local file, sends to kernel
colab download -s magi-train /content/output/checkpoints ./output/
colab stop -s magi-train
```

Or for one-shot work:

```bash
colab run --gpu T4 --timeout 900 train.py
```

Key facts from the `COLAB_SKILL.md`:
- **Kernel state persists** across `colab exec` calls in the same session — imports,
  variables, and defined functions survive. You don't need a single monolithic exec.
- **`colab install`** uses `uv pip install --system` (falls back to `pip`). No need
  to `pip install` inside exec calls and fight websocket timeouts.
- **`colab exec -f file.py`** reads the local file and transmits it to the remote
  kernel. No manual upload needed for scripts.
- **`colab upload / download`** handle file sync. No tar needed for simple file trees.
- **`colab run`** = `new` + `exec` + `stop` in one command. `--keep` preserves the
  session afterward. Exit codes propagate.

## Quick GPU check

```bash
echo 'import torch; print(torch.cuda.get_device_name(0))' > /tmp/gpu_test.py
colab run --gpu T4 /tmp/gpu_test.py
# → GPU: Tesla T4
```

## MAGI smoke test (self-contained, no magi imports)

```bash
colab run --gpu T4 tests/magi_smoke.py
# → GPU: Tesla T4
# → Params: 6,443,776  (24.6 MiB)
# → Loss: 8.7520  Step: 869ms  tok/s: 2
# → Generate: 1 → 6 tokens  PASS
```

The script inlines the model architecture — no tar, no uploads, no spaCy, no
magi package needed. `colab run` sends the script to a fresh T4 VM, runs it,
and tears down. 6W1H axis IDs are integers 0-6 added to token embeddings.

## What went wrong (2026-06-15 session)

The agent's mental model was partly right (build up remote state incrementally,
upload files, run training) but the implementation was overcomplicated:

| What the agent did | What it should have done |
|--------------------|--------------------------|
| Tarred the repo into a 112MB archive, uploaded it, extracted manually | `colab install` + `colab upload` individual directories |
| `colab exec --file setup.sh` — tried to run bash in a Python kernel | `colab exec -f setup.py` or pipe to `colab console` |
| `pip install` inside exec calls (hit websocket timeouts at 2+ min) | `colab install -s <name>` — a separate CLI command, no kernel involved |
| Tried `subprocess.Popen` to background training inside exec | Unnecessary — kernel state persists, just call `colab exec` again |
| `--exclude='output'` nuked `src/magi/model/output/` from tar | Anchored path `--exclude='./output'`, or skip the tar approach entirely |
| Never used `colab download` to retrieve checkpoints | It's a built-in command |
| Postmortem blamed "tool immaturity" for websocket drops | Websocket drops during long exec calls are expected — the fix is `colab install` + shorter exec calls |

The root cause: the agent didn't discover `colab install` and `colab download`,
so it reinvented them badly inside the kernel execution channel.

## Notebook (always works)

For training with Drive persistence across disconnects, use the browser notebook:
`notebooks/magi_v3_colab_training.ipynb` — upload via
[colab.research.google.com](https://colab.research.google.com).
