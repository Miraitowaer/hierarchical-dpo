#!/usr/bin/bash
# Execution-based accuracy + CodeBLEU for every model directory under eval_results.
#
#   bash evaluation.sh                       # all models below, one job at a time
#   MODELS="base" bash evaluation.sh         # one model only
#   JOBS=2 bash evaluation.sh                # two directions at once (16 workers total)
#   RUN_CODEBLEU=0 bash evaluation.sh        # execution-based only
#
# Expects: evaluation/eval_results/<model>/transcoder_<src>-<tgt>.json
# Reports: evaluation/evaluator/execution_based/transcoder_evaluation_reports/<model>/
# Summary: evaluation/eval_results/<model>/summary.json
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULTS_ROOT="${RESULTS_ROOT:-$ROOT/evaluation/eval_results}"
EVAL_PY="$ROOT/evaluation/evaluator/execution_based/transcoder_eval.py"
MATCH_PY="$ROOT/evaluation/evaluator/match_based/match_eval.py"
PYTHON_BIN="${PYTHON_BIN:-python}"

MODELS="${MODELS:-base Deepseek-coder-6.7b-instruct-code hdpo}"
DIRECTIONS="${DIRECTIONS:-cpp:python python:cpp cpp:java java:cpp java:python python:java}"
JOBS="${JOBS:-1}"
RUN_CODEBLEU="${RUN_CODEBLEU:-1}"
LOG_DIR="$ROOT/log/eval-$(date +%Y-%m-%d_%H-%M-%S)"
mkdir -p "$LOG_DIR"

echo "results : $RESULTS_ROOT"
echo "models  : $MODELS"
echo "jobs    : $JOBS"
echo "logs    : $LOG_DIR"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader 2>/dev/null || true

run_exec_one() {
  local model="$1" src="$2" tgt="$3"
  local input="$RESULTS_ROOT/$model/transcoder_${src}-${tgt}.json"
  local report="$ROOT/evaluation/evaluator/execution_based/transcoder_evaluation_reports/$model/${src}_to_${tgt}.txt"
  local log="$LOG_DIR/exec_${model}_${src}-${tgt}.log"
  if [ ! -s "$input" ]; then
    echo "[skip] exec $model $src->$tgt: missing $input"
    return 0
  fi
  "$PYTHON_BIN" "$EVAL_PY" --source_lang "$src" --target_lang "$tgt" \
      --eval_file "$input" --model "$model" > "$log" 2>&1
  local rc=$?
  local acc
  acc=$(grep -m1 '^Accuracy:' "$report" 2>/dev/null | awk '{print $2}')
  echo "[exec] $model $src->$tgt rc=$rc accuracy=${acc:-NA}"
}

run_codebleu_one() {
  local model="$1" src="$2" tgt="$3"
  local input="$RESULTS_ROOT/$model/transcoder_${src}-${tgt}.json"
  local out="$RESULTS_ROOT/$model/codebleu_${src}-${tgt}.json"
  local log="$LOG_DIR/codebleu_${model}_${src}-${tgt}.log"
  if [ ! -s "$input" ]; then
    echo "[skip] codebleu $model $src->$tgt: missing $input"
    return 0
  fi
  "$PYTHON_BIN" "$MATCH_PY" --input_file "$input" --codebleu --output_file "$out" > "$log" 2>&1
  echo "[codebleu] $model $src->$tgt rc=$?"
}

all_tasks() {
  local model d
  for model in $MODELS; do
    for d in $DIRECTIONS; do
      echo "$model ${d%%:*} ${d##*:}"
    done
  done
}

export ROOT RESULTS_ROOT EVAL_PY MATCH_PY PYTHON_BIN LOG_DIR
export -f run_exec_one run_codebleu_one

echo "=== execution-based evaluation ==="
all_tasks | xargs -n3 -P "$JOBS" bash -c 'run_exec_one "$0" "$1" "$2"'

if [ "$RUN_CODEBLEU" = "1" ]; then
  echo "=== CodeBLEU ==="
  all_tasks | xargs -n3 -P "$JOBS" bash -c 'run_codebleu_one "$0" "$1" "$2"'
fi

echo "=== summary ==="
"$PYTHON_BIN" "$ROOT/evaluation/summarize_eval.py" \
    --results_root "$RESULTS_ROOT" --models "$MODELS"
