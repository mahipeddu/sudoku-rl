#!/usr/bin/env bash
# Train + evaluate all runs back to back, unattended.   Usage: bash scripts/overnight.sh
#   STEPS (default 300)   steps for every run
#   EXTEND (optional)     afterwards, continue the 0.6B / 1.7B / 4B runs to this many steps
#   END_AT                training stops at this time (default: the next 11:30); evaluation still runs
#
# Safe to re-run at any time, including after a crash or power cut (scripts/on_boot.sh does that):
# - finished training and finished evaluations are skipped; unfinished runs resume from their last
#   complete checkpoint; half-written checkpoints are moved to results/<run>/_incomplete/
# - a failed job is retried; if a resume keeps failing on a damaged checkpoint, that checkpoint is
#   moved to results/<run>/_suspect/ and the run resumes from the one before
# - models load offline from the local cache, so network drops cannot break a run
# - only one chain runs at a time (lock file)
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
exec 9> logs/overnight.lock
if ! flock -n 9; then echo "another chain is already running"; exit 0; fi
source .venv/bin/activate
# All models are in the local HF cache. Without this, vLLM/Unsloth still query the Hub on every load,
# and a network drop kills the run (this happened on the first night).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ -z "${END_AT:-}" ]; then
  if [ "$(date +%H)" -lt 11 ]; then END_AT="today 11:30"; else END_AT="tomorrow 11:30"; fi
fi
END=$(date -d "$END_AT" +%s)
STEPS=${STEPS:-300}
say() { echo "[$(date '+%a %H:%M')] $*" | tee -a logs/overnight.log; }
say "chain start, training stops at $(date -d @$END '+%a %H:%M')"

# The fixed test set is in git; restore it if it was damaged.
if ! git diff --quiet -- data/test_set.jsonl 2>/dev/null; then
  say "data/test_set.jsonl differs from git: restoring it"
  git checkout -- data/test_set.jsonl
fi

complete() {  # checkpoint dir -> 0 if fully written (curriculum.json is written last)
  local f
  for f in adapter_model.safetensors trainer_state.json curriculum.json; do [ -s "$1/$f" ] || return 1; done
}
checkpoints() {  # run -> its complete checkpoint dirs, oldest first
  local c
  for c in $(ls -d results/$1/checkpoint-* 2>/dev/null | grep -E '/checkpoint-[0-9]+$' | sort -V); do
    complete "$c" && echo "$c"
  done
}
latest() { checkpoints "$1" | tail -1; }
tidy() {  # run -> move half-written checkpoints aside
  local c
  for c in $(ls -d results/$1/checkpoint-* 2>/dev/null | grep -E '/checkpoint-[0-9]+$'); do
    complete "$c" && continue
    mkdir -p results/$1/_incomplete
    mv "$c" "results/$1/_incomplete/$(basename "$c").$(date +%s)"
    say "moved half-written $c to results/$1/_incomplete/"
  done
}
evaluated() { grep -q ",$(basename "$2")," "results/$1/eval.csv" 2>/dev/null; }
ensure_disk() {  # free space by deleting optimizer states that are no longer needed
  local free; free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
  [ "$free" -ge 4 ] && return
  say "low disk (${free} GB free): deleting optimizer.pt from all but the latest checkpoint of each run"
  local d keep c
  for d in results/grpo_*; do
    keep=$(latest "$(basename "$d")")
    for c in $(checkpoints "$(basename "$d")"); do [ "$c" != "$keep" ] && rm -f "$c/optimizer.pt"; done
  done
}
evaluate() {  # run, model, checkpoint dir; one retry
  local attempt
  for attempt in 1 2; do
    if python -m src.evaluate --model "$2" --run "$1" --lora "$3" >> logs/$1.eval.log 2>&1; then
      say "eval $1 $(basename "$3") exit 0"; return 0
    fi
    say "eval $1 $(basename "$3") failed (attempt $attempt), see logs/$1.eval.log"
    sleep 30
  done
  return 1
}

run() {  # config, base model, run name (must match the config), steps
  local cfg=$1 model=$2 name=$3 steps=$4
  tidy "$name"
  if complete "results/$name/checkpoint-$steps"; then
    say "train $name: already at step $steps, skipping"
  else
    local attempt rc start resume left
    for attempt in 1 2 3; do
      left=$(( END - $(date +%s) ))
      if [ $left -lt 1800 ]; then say "skip $name: less than 30 min left"; break; fi
      ensure_disk
      resume=""; [ -n "$(latest "$name")" ] && resume="--resume"
      start=$(stat -c %s logs/$name.train.log 2>/dev/null || echo 0)
      say "train $name to step $steps ${resume:+(resume from $(basename "$(latest "$name")")) }attempt $attempt, at most $((left / 60)) min"
      timeout --signal=INT --kill-after=120 $left \
        python -m src.train --config configs/$cfg.yaml --max_steps $steps $resume >> logs/$name.train.log 2>&1
      rc=$?
      say "train $name exit $rc (124 = stopped at deadline)"
      if [ $rc -eq 0 ] || [ $rc -eq 124 ]; then break; fi
      tidy "$name"
      # A resume that dies while reading the checkpoint: set that checkpoint aside, use the one before.
      if [ -n "$resume" ] && tail -c +$((start + 1)) logs/$name.train.log |
          grep -qiE "safetensors|unpickl|pickle|EOFError|zipfile|central directory|HeaderTooLarge|JSONDecodeError|corrupt"; then
        local bad; bad=$(latest "$name")
        mkdir -p results/$name/_suspect && mv "$bad" results/$name/_suspect/
        say "$bad looks damaged: moved to results/$name/_suspect/"
      fi
      sleep 60
    done
  fi
  local last; last=$(latest "$name")
  if [ -z "$last" ]; then say "no checkpoint for $name, see logs/$name.train.log"; return; fi
  if evaluated "$name" "$last"; then say "eval $name $(basename "$last"): already done, skipping"; return; fi
  evaluate "$name" "$model" "$last"
}

# Priority order: the scale experiment first, then curriculum / transfer, then the TinyZero comparison.
run qwen3-1.7b            Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b            $STEPS
run qwen3-0.6b            Qwen/Qwen3-0.6B-Base grpo_qwen3-0.6b            $STEPS
run qwen3-4b              Qwen/Qwen3-4B-Base   grpo_qwen3-4b              $STEPS
run qwen3-1.7b-curriculum Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-curriculum $STEPS
run qwen3-1.7b-transfer   Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-4x4only    $STEPS
run qwen2.5-1.5b          Qwen/Qwen2.5-1.5B    grpo_qwen2.5-1.5b          $STEPS

# Optional: continue the scale runs to EXTEND steps (resumed from their last checkpoint).
if [ "${EXTEND:-0}" -gt "$STEPS" ]; then
  run qwen3-0.6b Qwen/Qwen3-0.6B-Base grpo_qwen3-0.6b $EXTEND
  run qwen3-1.7b Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b $EXTEND
  run qwen3-4b   Qwen/Qwen3-4B-Base   grpo_qwen3-4b   $EXTEND
fi

# Left-over time: evaluate the intermediate checkpoints (learning curves), smallest runs first.
for spec in grpo_qwen3-0.6b:Qwen/Qwen3-0.6B-Base grpo_qwen3-1.7b:Qwen/Qwen3-1.7B-Base \
            grpo_qwen3-1.7b-curriculum:Qwen/Qwen3-1.7B-Base grpo_qwen3-1.7b-4x4only:Qwen/Qwen3-1.7B-Base \
            grpo_qwen2.5-1.5b:Qwen/Qwen2.5-1.5B grpo_qwen3-4b:Qwen/Qwen3-4B-Base; do
  name=${spec%%:*}; model=${spec#*:}
  for c in $(checkpoints "$name"); do
    evaluated "$name" "$c" && continue
    if [ $(( END - $(date +%s) )) -lt 600 ]; then say "deadline: stop intermediate evals"; break 2; fi
    evaluate "$name" "$model" "$c"
  done
done
say "chain done"
