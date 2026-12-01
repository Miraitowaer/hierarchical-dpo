#!/usr/bin/bash
# One-click SFT launcher.
#
#   bash train.sh                          # code modality, all visible GPUs
#   MODALS="code NL DFG AST" bash train.sh # several modalities in sequence
#   NUM_GPUS=4 bash train.sh               # limit the GPU count
#   MODEL_PATH=/path/to/model bash train.sh
#   USE_LORA=1 bash train.sh               # adapter tuning (fits easily on 2x80G)
#   DS_CONFIG=zero2 bash train.sh          # full FT without CPU optimizer offload
#   EXTRA_ARGS="--max_steps 20" bash train.sh   # quick smoke test
#
# Every path is derived from this script's location, and the launcher stops
# early with an explicit message when the machine, the model or the data are
# not ready.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODEL_PATH="${MODEL_PATH:-$ROOT/checkpoint/base}"
RUN_NAME="${RUN_NAME:-Deepseek-coder-6.7b-instruct}"
MODALS=(${MODALS:-code})
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="$ROOT/data/XLCoST-Instruct/Tuning"

USE_LORA="${USE_LORA:-0}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}"
MERGE_LORA_ON_SAVE="${MERGE_LORA_ON_SAVE:-False}"

if [ "$USE_LORA" = "1" ]; then
  # Adapter tuning: optimizer state is tiny, so no CPU offload is needed and
  # the micro-batch can go up. Effective batch stays at 16.
  DS_CONFIG="${DS_CONFIG:-zero2}"
  PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
  PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-8}"
  GRAD_ACCUM="${GRAD_ACCUM:-2}"
  LR="${LR:-2e-4}"
  LORA_ARGS=(--use_lora True --lora_r "$LORA_R" --lora_alpha "$LORA_ALPHA"
             --lora_dropout "$LORA_DROPOUT" --lora_target_modules "$LORA_TARGET_MODULES"
             --merge_lora_on_save "$MERGE_LORA_ON_SAVE")
  OUTPUT_SUFFIX="-lora"
else
  # With the paper's 8x96GB setup, ZeRO-2 shards the Adam state across GPUs and
  # fits without CPU offload.  Smaller allocations fall back to ZeRO-2 offload.
  DS_CONFIG="${DS_CONFIG:-auto}"
  PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
  PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
  GRAD_ACCUM="${GRAD_ACCUM:-}"
  EFFECTIVE_BATCH="${EFFECTIVE_BATCH:-64}"
  LR="${LR:-2e-5}"
  LORA_ARGS=()
  OUTPUT_SUFFIX=""
fi

EVAL_STEPS="${EVAL_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
# DeepSpeed checkpoints also contain optimizer state. Keep the default
# disk-friendly (final model only) unless checkpointing is explicitly enabled.
SAVE_STRATEGY="${SAVE_STRATEGY:-no}"

if [ "$SAVE_STRATEGY" = "no" ]; then
  SAVE_ARGS=(--save_strategy "no" --load_best_model_at_end False)
else
  SAVE_ARGS=(
    --save_strategy "steps"
    --save_steps "$EVAL_STEPS"
    --save_total_limit "$SAVE_TOTAL_LIMIT"
    --load_best_model_at_end True
  )
fi

timestamp() { date +"%Y-%m-%d_%H-%M-%S-%N"; }
LOG_DIR="$ROOT/log/$(timestamp)-$RANDOM"

# Reuse fragmented blocks instead of failing on a large single allocation
# (Adam's moment buffers are ~13GB per shard and hit exactly this).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

die() { echo "[error] $*" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
PY_BIN_PATH="$(command -v "$PYTHON_BIN" || true)"
[ -n "$PY_BIN_PATH" ] || die "python interpreter '$PYTHON_BIN' not found (set PYTHON_BIN)"

"$PY_BIN_PATH" - <<'PY' || die "missing python packages for $PY_BIN_PATH; install: torch transformers datasets accelerate deepspeed tensorboard jinja2"
import importlib.util, sys
missing = [m for m in ("torch", "transformers", "datasets", "accelerate", "deepspeed", "jinja2") if importlib.util.find_spec(m) is None]
if missing:
    print("missing packages:", ", ".join(missing), file=sys.stderr)
    sys.exit(1)
PY

GPU_COUNT=$("$PY_BIN_PATH" -c "import torch; print(torch.cuda.device_count())")
NUM_GPUS="${NUM_GPUS:-$GPU_COUNT}"
if [ "${NUM_GPUS:-0}" -lt 1 ]; then
  die "no visible GPU (torch reports $GPU_COUNT). Start the instance in GPU mode before launching training."
fi
if [ -z "$GRAD_ACCUM" ]; then
  WORLD_BATCH=$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GPUS))
  GRAD_ACCUM=$(((EFFECTIVE_BATCH + WORLD_BATCH - 1) / WORLD_BATCH))
fi

if [ "$DS_CONFIG" = "auto" ]; then
  if [ "$NUM_GPUS" -ge 8 ]; then
    DS_CONFIG=zero2
  else
    DS_CONFIG=offload
  fi
fi
case "$DS_CONFIG" in
  offload) DEEPSPEED_CONFIG="$ROOT/src/configs/deepspeed_config_zero2_offload.json" ;;
  *)       DEEPSPEED_CONFIG="$ROOT/src/configs/deepspeed_config_zero2.json" ;;
esac

DS_BIN="$(dirname "$PY_BIN_PATH")/deepspeed"
if [ -x "$DS_BIN" ]; then
  LAUNCHER=("$DS_BIN")
else
  LAUNCHER=("$PY_BIN_PATH" -m deepspeed.launcher.launch)
fi

[ -f "$MODEL_PATH/config.json" ] || die "model not found at $MODEL_PATH (expected config.json)"
[ -f "$DEEPSPEED_CONFIG" ] || die "missing deepspeed config $DEEPSPEED_CONFIG"

for MODAL in "${MODALS[@]}"; do
  [ -f "$DATA_ROOT/$MODAL/train.json" ] || die "missing $DATA_ROOT/$MODAL/train.json"
  [ -f "$DATA_ROOT/$MODAL/dev.json" ] || die "missing $DATA_ROOT/$MODAL/dev.json"
done

mkdir -p "$LOG_DIR"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi | tee "$LOG_DIR/nvidia-smi.txt"; fi

echo "root        : $ROOT"
echo "model       : $MODEL_PATH"
echo "modalities  : ${MODALS[*]}"
echo "gpus        : $NUM_GPUS"
echo "logs        : $LOG_DIR"
echo "deepspeed   : $DEEPSPEED_CONFIG"
if [ "$USE_LORA" = "1" ]; then echo "finetune    : lora (r=$LORA_R, alpha=$LORA_ALPHA)"; else echo "finetune    : full"; fi
echo "batch       : $PER_DEVICE_TRAIN_BATCH_SIZE x $GRAD_ACCUM x $NUM_GPUS = $((PER_DEVICE_TRAIN_BATCH_SIZE * GRAD_ACCUM * NUM_GPUS))"

for MODAL in "${MODALS[@]}"; do
  # Long graph serialisations (DFG/AST) need a larger window than plain code.
  case "$MODAL" in
    DFG|AST) DEFAULT_MAX_LEN=8192 ;;
    *)       DEFAULT_MAX_LEN=4096 ;;
  esac
  MAX_LEN="${MODEL_MAX_LENGTH_OVERRIDE:-$DEFAULT_MAX_LEN}"

  echo "=== training $RUN_NAME on $MODAL (max_len=$MAX_LEN) ==="
  "${LAUNCHER[@]}" \
      --num_gpus="$NUM_GPUS" \
      --master_port=$((29500 + RANDOM % 500)) \
      "$ROOT/src/train.py" \
      --model_name_or_path "$MODEL_PATH" \
      --torch_dtype float16 \
      --data_path "$DATA_ROOT/$MODAL/train.json" \
      --dev_data_path "$DATA_ROOT/$MODAL/dev.json" \
      --cache_dir "$ROOT/data_cache" \
      --output_dir "$ROOT/checkpoint/sft/$RUN_NAME-$MODAL$OUTPUT_SUFFIX" \
      ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
      --num_train_epochs 1 \
      --model_max_length "$MAX_LEN" \
      --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
      --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE" \
      --gradient_accumulation_steps "$GRAD_ACCUM" \
      --eval_strategy "steps" \
      --eval_steps "$EVAL_STEPS" \
      "${SAVE_ARGS[@]}" \
      --learning_rate "$LR" \
      --warmup_steps 100 \
      --logging_steps 10 \
      --lr_scheduler_type "cosine" \
      --report_to "tensorboard" \
      --gradient_checkpointing True \
      --dataloader_num_workers 2 \
      --fp16 True \
      --deepspeed "$DEEPSPEED_CONFIG" \
      ${EXTRA_ARGS:-} \
      2>&1 | tee -a "$LOG_DIR/$MODAL.log"
done
