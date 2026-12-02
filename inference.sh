#!/usr/bin/bash
# Baseline / checkpoint evaluation with vLLM.
#
#   bash inference.sh                                     # baseline checkpoint/base, all 6 directions
#   MODEL_PATH=checkpoint/sft/Deepseek-coder-6.7b-instruct-code-lora bash inference.sh
#   MODEL_PATH=checkpoint/base LORA_PATH=checkpoint/sft/Deepseek-coder-6.7b-instruct-code-lora bash inference.sh
#   DATA_FILES="transcoder_python-cpp.json" bash inference.sh
#   LIMIT=8 bash inference.sh                              # quick smoke test
#   GPU=1 GPU_UTIL=0.45 bash inference.sh                  # share a GPU with a running job
#
# Output: evaluation/eval_results/<RUN_NAME>/<data_file> (one subdirectory per model).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_PATH="${MODEL_PATH:-$ROOT/checkpoint/base}"
LORA_PATH="${LORA_PATH:-}"
DATA_DIR="${DATA_DIR:-$ROOT/data/testset}"
# Use the interpreter that has vLLM installed, or override with PYTHON_BIN.
PYTHON_BIN="${PYTHON_BIN:-python}"

die() { echo "[error] $*" >&2; exit 1; }

[ -x "$PYTHON_BIN" ] || die "python for vLLM not found: $PYTHON_BIN"
"$PYTHON_BIN" -c "import vllm" 2>/dev/null || die "vllm is missing in $PYTHON_BIN"

# A LoRA adapter directory contains adapter_config.json instead of the base weights.
if [ -z "$LORA_PATH" ] && [ -f "$MODEL_PATH/adapter_config.json" ]; then
  LORA_PATH="$MODEL_PATH"
  MODEL_PATH="$("$PYTHON_BIN" -c 'import json,sys;print(json.load(open(sys.argv[1]))["base_model_name_or_path"])' "$LORA_PATH/adapter_config.json")"
fi

[ -f "$MODEL_PATH/config.json" ] || die "base model not found: $MODEL_PATH"
if [ -n "$LORA_PATH" ] && [ ! -f "$LORA_PATH/adapter_model.safetensors" ]; then
  die "LoRA adapter weights not found: $LORA_PATH"
fi

RUN_NAME="${RUN_NAME:-$(basename "${LORA_PATH:-$MODEL_PATH}")}"
OUT_DIR="${OUT_DIR:-$ROOT/evaluation/eval_results/$RUN_NAME}"

GPU="${GPU:-1}"
GPU_UTIL="${GPU_UTIL:-0.85}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
LIMIT="${LIMIT:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

DEFAULT_FILES="transcoder_cpp-python.json transcoder_python-cpp.json
transcoder_cpp-java.json transcoder_java-cpp.json
transcoder_java-python.json transcoder_python-java.json"
DATA_FILES="${DATA_FILES:-$DEFAULT_FILES}"

LOG_DIR="$ROOT/log/infer-$(date +%Y-%m-%d_%H-%M-%S)-$RUN_NAME"
mkdir -p "$LOG_DIR" "$OUT_DIR"

export CUDA_VISIBLE_DEVICES="$GPU"
echo "model   : $MODEL_PATH"
echo "lora    : ${LORA_PATH:-<none>}"
echo "gpu     : $GPU (utilization cap $GPU_UTIL)"
echo "python  : $PYTHON_BIN"
echo "output  : $OUT_DIR"
echo "logs    : $LOG_DIR"

for DATA_FILE in $DATA_FILES; do
  SAVED="$OUT_DIR/$DATA_FILE"
  if [ "$SKIP_EXISTING" = "1" ] && [ -s "$SAVED" ] && [ "$LIMIT" = "0" ]; then
    echo "--- skip $DATA_FILE (already generated)"
    continue
  fi
  echo "=== $RUN_NAME on $DATA_FILE ==="
  "$PYTHON_BIN" "$ROOT/evaluation/vllm_inference.py" \
      --data_path "$DATA_DIR/$DATA_FILE" \
      --model_name_or_path "$MODEL_PATH" \
      --lora_path "$LORA_PATH" \
      --saved_path "$SAVED" \
      --gpu_memory_utilization "$GPU_UTIL" \
      --max_new_tokens "$MAX_NEW_TOKENS" \
      --max_model_len "$MAX_MODEL_LEN" \
      --max_num_seqs "$MAX_NUM_SEQS" \
      --limit "$LIMIT" \
      2>&1 | tee -a "$LOG_DIR/$DATA_FILE.log"
done
