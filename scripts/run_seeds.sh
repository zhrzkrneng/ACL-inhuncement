#!/usr/bin/env bash
# Train one config over several seeds, then summarise.
#
#   bash scripts/run_seeds.sh configs/clip_b32.yaml task2 concat [n_seeds]
#
# A single run cannot be reported: the spread over seeds is part of the result.
set -euo pipefail

CONFIG="${1:?usage: run_seeds.sh CONFIG TASK FUSION [N_SEEDS]}"
TASK="${2:?task1 or task2}"
FUSION="${3:?concat, align or cross}"
N="${4:-5}"

for ((seed = 0; seed < N; seed++)); do
  echo "=== ${TASK} ${FUSION} seed ${seed} ==="
  python -m src.train --config "$CONFIG" --task "$TASK" --fusion "$FUSION" --seed "$seed"
done

# Result cells are keyed by task, encoder and fusion; ask the config where.
CELL="$(python - "$CONFIG" "$TASK" "$FUSION" <<'PY'
import sys
from src.config import load_config
from src.train import result_dir
c = load_config(sys.argv[1]); c.data.task = sys.argv[2]; c.model.fusion = sys.argv[3]
print(result_dir(c))
PY
)"
python -m scripts.summarise "$CELL"
