#!/usr/bin/env bash
# Online hierarchical DPO with diff-mask for the Ours pipeline.
#
# Defaults used for the paper experiments:
#   max_pairs=4, num_generations=4, max_new_tokens=768, beta=0.2,
#   effective batch 256 (1 x 32 x 8 on eight GPUs), lr=5e-7, epochs=3,
#   context_k=0, GT anchors on, hierarchical pairs on, diff-mask on, FP16
#
# Environment overrides mirror the flags in train_online_dpo_mask_v3.py.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

SFT_MODEL_PATH="${SFT_MODEL_PATH:-$ROOT/checkpoint/sft/Deepseek-coder-6.7b-instruct-code}"
DATA_PATH="${DATA_PATH:-$ROOT/outputs/ours/sampled_dpo_data.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/ours/hdpo}"
LOG_DIR="${LOG_DIR:-$ROOT/log/ours}"

NUM_GPUS="${NUM_GPUS:-}"
ACCEL_CONFIG="${ACCEL_CONFIG:-}"
ACCEL_CONFIG_GPU="${ACCEL_CONFIG_GPU:-$ROOT/src/configs/accelerate_config.yaml}"
# Full-parameter DPO keeps AdamW states for 6.7B weights, which does not fit
# on a small GPU count.  Offload those states to host RAM in that case; the
# policy still lives on the GPU, so online generation stays fast.
ACCEL_CONFIG_SMALL="${ACCEL_CONFIG_SMALL:-$ROOT/src/configs/accelerate_config_zero2_offload.yaml}"
MIN_GPUS_FOR_GPU_OPTIMIZER="${MIN_GPUS_FOR_GPU_OPTIMIZER:-4}"

NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
MAX_PAIRS="${MAX_PAIRS:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-768}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
BETA="${BETA:-0.2}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-}"
EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-256}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-True}"
LR="${LR:-5e-7}"
EPOCHS="${EPOCHS:-3}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
CONTEXT_K="${CONTEXT_K:-0}"
MASK_LENGTH_NORM="${MASK_LENGTH_NORM:-False}"
INCLUDE_GT="${INCLUDE_GT:-True}"
HIERARCHICAL="${HIERARCHICAL:-True}"
USE_DIFF_MASK="${USE_DIFF_MASK:-True}"
TORCH_DTYPE="${TORCH_DTYPE:-float16}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
# Saving DeepSpeed optimizer states is expensive; the final model is always
# written after training, so periodic checkpoints are opt-in.
SAVE_STEPS="${SAVE_STEPS:-0}"
SEED="${SEED:-42}"
EXEC_TIMEOUT="${EXEC_TIMEOUT:-120}"
COMPILE_TIMEOUT="${COMPILE_TIMEOUT:-120}"
EXEC_MEMORY_MB="${EXEC_MEMORY_MB:-2048}"
EXEC_WORKERS="${EXEC_WORKERS:-8}"

die() { echo "[error] $*" >&2; exit 1; }

[ -f "$SFT_MODEL_PATH/config.json" ] || die "merged SFT model not found at $SFT_MODEL_PATH"
if [ -f "$SFT_MODEL_PATH/adapter_config.json" ]; then
  die "$SFT_MODEL_PATH is a LoRA adapter; run compare_baseline/common/merge_sft.py first"
fi
weights_found=0
for pattern in "$SFT_MODEL_PATH"/*.safetensors "$SFT_MODEL_PATH"/pytorch_model*.bin; do
  if [ -e "$pattern" ]; then
    weights_found=1
    break
  fi
done
if [ "$weights_found" -eq 0 ]; then
  die "no model weights found in $SFT_MODEL_PATH"
fi
[ -s "$DATA_PATH" ] || die "training data is missing or empty: $DATA_PATH"
[ -f "$ROOT/src/ours/train_online_dpo_mask_v3.py" ] || die "training script is missing"

"$PYTHON_BIN" - <<'PY' || die "training dependencies are incomplete; install torch transformers datasets accelerate deepspeed peft tensorboard"
import importlib.util
import sys

missing = [
    name
    for name in ("torch", "transformers", "datasets", "accelerate", "deepspeed", "peft", "tensorboard")
    if importlib.util.find_spec(name) is None
]
if missing:
    print("missing packages: " + ", ".join(missing), file=sys.stderr)
    sys.exit(1)
PY

GPU_COUNT="$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')"
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" = "auto" ]; then
  NUM_GPUS="$GPU_COUNT"
fi
if [ "$NUM_GPUS" -lt 1 ]; then
  die "no visible GPU (torch reports $GPU_COUNT); online DPO needs at least one GPU"
fi
if [ "$NUM_GPUS" -gt "$GPU_COUNT" ]; then
  die "NUM_GPUS=$NUM_GPUS but torch only sees $GPU_COUNT GPU(s)"
fi
if [ -z "$GRAD_ACCUM" ]; then
  WORLD_BATCH=$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GPUS))
  GRAD_ACCUM=$(((EFFECTIVE_BATCH + WORLD_BATCH - 1) / WORLD_BATCH))
fi

if [ -z "$ACCEL_CONFIG" ]; then
  if [ "$NUM_GPUS" -lt "$MIN_GPUS_FOR_GPU_OPTIMIZER" ]; then
    ACCEL_CONFIG="$ACCEL_CONFIG_SMALL"
  else
    ACCEL_CONFIG="$ACCEL_CONFIG_GPU"
  fi
fi
[ -f "$ACCEL_CONFIG" ] || die "accelerate config not found: $ACCEL_CONFIG"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
# An inherited 0 or malformed value makes OpenMP print `libgomp: Invalid value`.
if ! [[ "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=8
fi

PORT=$((29500 + RANDOM % 500))
CMD=(
  "$PYTHON_BIN" -m accelerate.commands.launch
  --config_file "$ACCEL_CONFIG"
  --num_processes "$NUM_GPUS"
  --main_process_port "$PORT"
  "$ROOT/src/ours/train_online_dpo_mask_v3.py"
  --sft_model_path "$SFT_MODEL_PATH"
  --data_path "$DATA_PATH"
  --output_dir "$OUTPUT_DIR"
  --num_generations "$NUM_GENERATIONS"
  --max_pairs "$MAX_PAIRS"
  --max_new_tokens "$MAX_NEW_TOKENS"
  --temperature "$TEMPERATURE"
  --top_p "$TOP_P"
  --beta "$BETA"
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE"
  --gradient_accumulation_steps "$GRAD_ACCUM"
  --gradient_checkpointing "$GRADIENT_CHECKPOINTING"
  --learning_rate "$LR"
  --num_train_epochs "$EPOCHS"
  --max_length "$MAX_LENGTH"
  --context_k "$CONTEXT_K"
  --mask_length_norm "$MASK_LENGTH_NORM"
  --include_gt "$INCLUDE_GT"
  --use_hierarchical_pairs "$HIERARCHICAL"
  --use_diff_mask "$USE_DIFF_MASK"
  --torch_dtype "$TORCH_DTYPE"
  --execution_timeout "$EXEC_TIMEOUT"
  --compile_timeout "$COMPILE_TIMEOUT"
  --memory_limit_mb "$EXEC_MEMORY_MB"
  --execution_workers "$EXEC_WORKERS"
  --logging_steps "$LOGGING_STEPS"
  --save_steps "$SAVE_STEPS"
  --seed "$SEED"
)

echo "root        : $ROOT"
echo "model       : $SFT_MODEL_PATH"
echo "data        : $DATA_PATH ($(wc -l < "$DATA_PATH") rows)"
echo "output      : $OUTPUT_DIR"
echo "processes   : $NUM_GPUS"
echo "accelerate  : $ACCEL_CONFIG"
echo "pairs/gen   : $MAX_PAIRS / $NUM_GENERATIONS"
echo "lr/epochs   : $LR / $EPOCHS"
echo "batch       : $PER_DEVICE_TRAIN_BATCH_SIZE x $GRAD_ACCUM x $NUM_GPUS = $((PER_DEVICE_TRAIN_BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"
echo "context_k   : $CONTEXT_K (mask_length_norm=$MASK_LENGTH_NORM)"
echo "ablation    : include_gt=$INCLUDE_GT hierarchical=$HIERARCHICAL diff_mask=$USE_DIFF_MASK"
echo "precision   : $TORCH_DTYPE"
echo "sandbox     : ${EXEC_TIMEOUT}s / ${EXEC_MEMORY_MB}MB / ${EXEC_WORKERS} workers"
echo "log         : $LOG_DIR/train.log"

if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a EXTRA <<<"$EXTRA_ARGS"
  CMD+=("${EXTRA[@]}")
fi

"${CMD[@]}" 2>&1 | tee -a "$LOG_DIR/train.log"
