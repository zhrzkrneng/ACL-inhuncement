#!/usr/bin/env bash
# Train every cell of docs/knowledge-plan.md (Amendment 3) over seeds 0..N-1.
#
#   bash scripts/run_knowledge.sh [n_seeds]
#
# Skips a (cell, seed) whose result file exists, so it can be re-run after a
# restart. Delete a cell's directory to force it.
set -euo pipefail

N="${1:-10}"
CONFIG=configs/clip_b32_xglm.yaml
TASK=task1

run() {  # run CELL_DIR SEED [extra train args...]
  local dir="$1" seed="$2"; shift 2
  if [[ -f "runs/bhm/${TASK}/clip-b32+xglm-564m/${dir}/seed${seed}.json" ]]; then
    echo "skip ${dir} seed ${seed}"; return
  fi
  echo "=== ${dir} seed ${seed} ==="
  python -m src.train --config "$CONFIG" --task "$TASK" --fusion concat \
    --seed "$seed" "$@" | tail -2
}

for ((seed = 0; seed < N; seed++)); do
  run concat "$seed"
  run concat+objects "$seed" --knowledge objects
  run concat+objects-shuffled "$seed" --knowledge objects --knowledge-control shuffled
  run concat+person "$seed" --knowledge person
  run concat+nonperson "$seed" --knowledge nonperson
done
echo "all cells done"
