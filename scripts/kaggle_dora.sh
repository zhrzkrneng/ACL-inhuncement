#!/usr/bin/env bash
# Train DORA on BHM over several seeds, on a Kaggle (or Colab) GPU notebook.
#
#   bash scripts/kaggle_dora.sh task1 5 /kaggle/working/runs
#   bash scripts/kaggle_dora.sh task1 1 /kaggle/working/runs --epochs 1 --limit 64
#
# Arguments after the third go to scripts.train_dora unchanged, so the second
# line is a one-minute smoke run that also tells you the seconds per step.
#
# A seed whose result file already exists is skipped, so after a session ends
# you run the same line again and it continues with the next seed.
#
# FIRST_SEED (default 0) starts the count elsewhere, for a task that does not fit
# in one session: FIRST_SEED=3 bash scripts/kaggle_dora.sh task1 2 runs trains
# seeds 3 and 4. Each session then holds only its own seeds; copy the result
# files into one folder before judging the cell.
set -euo pipefail

TASK="${1:?usage: kaggle_dora.sh task1|task2 [N_SEEDS] [OUT_DIR] [train_dora args...]}"
N="${2:-5}"
OUT="${3:-runs}"
shift $(( $# < 3 ? $# : 3 ))

python -m pip install -q -r requirements-dora.txt
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__)
assert int(transformers.__version__.split(".")[0]) < 5, "transformers 5.x changes CLIP image features"
# Building the XGLM tokenizer imports this; a sentencepiece/protobuf mismatch
# would otherwise surface only after the data download, at the first model load.
try:
    from sentencepiece import sentencepiece_model_pb2  # noqa: F401
except Exception as error:
    raise SystemExit(f"sentencepiece does not match protobuf ({type(error).__name__}); see requirements-dora.txt")
if not torch.cuda.is_available():
    raise SystemExit("no GPU: turn on a GPU accelerator in the notebook settings")
print("GPU:", torch.cuda.get_device_name(0),
      f"| {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
PY

python -m scripts.download_bhm --root data/bhm

export TOKENIZERS_PARALLELISM=false
FIRST="${FIRST_SEED:-0}"
for ((seed = FIRST; seed < FIRST + N; seed++)); do
  echo "=== ${TASK} DORA seed ${seed} ==="
  python -m scripts.train_dora --task "$TASK" --seed "$seed" --output-dir "$OUT" "$@"
done

# The folder depends on the settings (a smoke run, a shortened run), so ask.
CELL="$(python -m scripts.train_dora --task "$TASK" --output-dir "$OUT" "$@" --print-cell)"
python -m scripts.summarise "$CELL"
echo
echo "results: $CELL  (seed*.json and seed*.preds.npz; a few hundred KB in all)"
