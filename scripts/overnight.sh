#!/usr/bin/env bash
# Train + evaluate the reduced run set back to back, unattended.
# Training stops at END_AT (default: the next 11:30); the last saved checkpoint is still evaluated.
# A failed run is logged and the chain moves on.   Usage: bash scripts/overnight.sh
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs

if [ -z "${END_AT:-}" ]; then
  if [ "$(date +%H)" -lt 11 ]; then END_AT="today 11:30"; else END_AT="tomorrow 11:30"; fi
fi
END=$(date -d "$END_AT" +%s)
say() { echo "[$(date '+%a %H:%M')] $*" | tee -a logs/overnight.log; }
say "chain start, training stops at $(date -d @$END '+%a %H:%M')"

run() {  # config, base model, run name (must match the config), steps
  local cfg=$1 model=$2 name=$3 steps=$4
  local left=$(( END - $(date +%s) ))
  if [ $left -lt 1800 ]; then say "skip $name: less than 30 min left"; return; fi
  say "train $name ($steps steps, at most $((left / 60)) min)"
  timeout --signal=INT --kill-after=120 $left \
    python -m src.train --config configs/$cfg.yaml --max_steps $steps > logs/$name.train.log 2>&1
  say "train $name exit $? (124 = stopped at deadline)"
  local last=$(ls -d results/$name/checkpoint-* 2>/dev/null | sort -V | tail -1)
  if [ -z "$last" ]; then say "no checkpoint for $name, see logs/$name.train.log"; return; fi
  python -m src.evaluate --model $model --run $name --lora $last > logs/$name.eval.log 2>&1
  say "eval $name ($last) exit $?"
}

STEPS=${STEPS:-300}
# Priority order: the scale experiment first, then curriculum / transfer, then the TinyZero comparison.
run qwen3-1.7b            Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b            $STEPS
run qwen3-0.6b            Qwen/Qwen3-0.6B-Base grpo_qwen3-0.6b            $STEPS
run qwen3-4b              Qwen/Qwen3-4B-Base   grpo_qwen3-4b              $STEPS
run qwen3-1.7b-curriculum Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-curriculum $STEPS
run qwen3-1.7b-transfer   Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-4x4only    $STEPS
run qwen2.5-1.5b          Qwen/Qwen2.5-1.5B    grpo_qwen2.5-1.5b          $STEPS

# Left-over time: evaluate the intermediate checkpoints (learning curves), smallest runs first.
for spec in grpo_qwen3-0.6b:Qwen/Qwen3-0.6B-Base grpo_qwen3-1.7b:Qwen/Qwen3-1.7B-Base \
            grpo_qwen3-1.7b-curriculum:Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-4x4only:Qwen/Qwen3-1.7B-Base \
            grpo_qwen2.5-1.5b:Qwen/Qwen2.5-1.5B grpo_qwen3-4b:Qwen/Qwen3-4B-Base; do
  name=${spec%%:*}; model=${spec#*:}
  for c in $(ls -d results/$name/checkpoint-* 2>/dev/null | sort -V); do
    grep -q ",$(basename $c)," results/$name/eval.csv 2>/dev/null && continue  # already evaluated
    if [ $(( END - $(date +%s) )) -lt 600 ]; then say "deadline: stop intermediate evals"; break 2; fi
    python -m src.evaluate --model $model --run $name --lora $c >> logs/$name.eval.log 2>&1
    say "eval $name $(basename $c) exit $?"
  done
done
say "chain done"
