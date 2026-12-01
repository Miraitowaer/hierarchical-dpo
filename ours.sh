#!/usr/bin/env bash
# One-click launcher for the Ours pipeline:
#   difficulty-aware sampling (RQ1) -> online hierarchical DPO + diff-mask.
#
#   bash ours.sh                       # prepare -> evaluate -> sample -> train
#   STAGE=data bash ours.sh            # only build the DPO training data
#   STAGE=evaluate bash ours.sh        # re-run CodeBLEU scoring only
#   STAGE=train NUM_GPUS=4 bash ours.sh
#   RUN_SFT=1 bash ours.sh             # train the SFT model first if missing
#   DEVICE=cpu LIMIT=2 STAGE=evaluate bash ours.sh   # smoke test
#
# Every path is derived from this file's location. Set any *_PATH/*_DIR
# variable below to override it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
STAGE="${STAGE:-all}"

# An inherited 0 or malformed value makes OpenMP print `libgomp: Invalid value`
# from every Python helper this script starts.
if ! [[ "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=8
fi

DEVICE="${DEVICE:-}"
NUM_GPUS="${NUM_GPUS:-auto}"

BASE_MODEL="${BASE_MODEL:-$ROOT/checkpoint/base}"
SFT_RUN_NAME="${SFT_RUN_NAME:-Deepseek-coder-6.7b-instruct}"
SFT_USE_LORA="${SFT_USE_LORA:-0}"
SFT_ADAPTER="${SFT_ADAPTER:-$ROOT/checkpoint/sft/${SFT_RUN_NAME}-code-lora}"
SFT_FULL="${SFT_FULL:-$ROOT/checkpoint/sft/${SFT_RUN_NAME}-code}"
if [ "$SFT_USE_LORA" = "1" ]; then
  SFT_MODEL="${SFT_MODEL:-$ROOT/checkpoint/sft/${SFT_RUN_NAME}-code-merged}"
else
  SFT_MODEL="${SFT_MODEL:-$SFT_FULL}"
fi

DATA_PATH="${DATA_PATH:-$ROOT/data/XLCoST-Instruct/Tuning/code/train.json}"
OUT_ROOT="${OUT_ROOT:-$ROOT/outputs/ours}"
EVAL_DIR="${EVAL_DIR:-$OUT_ROOT/codebleu}"
SAMPLED_DATA="${SAMPLED_DATA:-$OUT_ROOT/sampled_dpo_data.jsonl}"
DPO_OUTPUT="${DPO_OUTPUT:-$OUT_ROOT/hdpo}"

RUN_SFT="${RUN_SFT:-0}"
FORCE_SFT="${FORCE_SFT:-0}"

PER_CATEGORY_LIMIT="${PER_CATEGORY_LIMIT:-0}"
LIMIT="${LIMIT:-0}"
MAX_NEW_TOKENS_EVAL="${MAX_NEW_TOKENS_EVAL:-1024}"
MAX_LENGTH_EVAL="${MAX_LENGTH_EVAL:-4096}"
if [ -z "${EVAL_BATCH_SIZE:-}" ]; then
  if [ "$DEVICE" = "cpu" ]; then EVAL_BATCH_SIZE=1; else EVAL_BATCH_SIZE=16; fi
fi

SAMPLE_COUNT="${SAMPLE_COUNT:-3000}"
SAMPLE_TEMP="${SAMPLE_TEMP:-1.0}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"

LOG_ROOT="${LOG_ROOT:-$ROOT/log/ours-$(date +%Y%m%d-%H%M%S)}"

usage() {
  cat <<'EOF'
Usage: bash ours.sh [STAGE=...]

Stages:
  all        prepare -> evaluate -> merge -> sample -> train (default)
  data       prepare -> evaluate -> merge -> sample (no DPO training)
  sft        train the full-parameter SFT model with train.sh
  prepare    reuse the full SFT model (merge only when SFT_USE_LORA=1)
  evaluate   score the SFT model with CodeBLEU on all GPUs
  merge      merge per-rank CodeBLEU shards
  sample     difficulty-weighted sample from the merged results
  train      run online hierarchical DPO with diff-mask

Useful overrides:
  RUN_SFT=1             train the SFT model if it is missing
  NUM_GPUS=4            limit the GPU count
  DEVICE=cpu            single-process CPU evaluation smoke test
  LIMIT=2               only evaluate two samples per rank
  EVAL_BATCH_SIZE=32    prompts decoded per generate() call (VRAM permitting)
  PER_CATEGORY_LIMIT=N  cap samples per translation direction (0 = full pool)
  SAMPLE_COUNT=3000     rows kept by difficulty-weighted sampling
  MAX_PAIRS=4           preference pairs mined per prompt in DPO
  NUM_GENERATIONS=4     online rollouts sampled per prompt in DPO
  EPOCHS=3 GRAD_ACCUM=32
  ACCEL_CONFIG=/path    override the DeepSpeed/Accelerate config
  SFT_MODEL=/path       reuse an existing merged model
  DPO_OUTPUT=/path      write the DPO run elsewhere

An interrupted `evaluate` resumes from the finished rows of each rank; pass a
different LIMIT/EVAL_BATCH_SIZE or model and the stale shards are discarded.
EOF
}

die() { echo "[error] $*" >&2; exit 1; }
note() { echo "[ours] $*"; }

available_memory_gb() {
  if [ -r /sys/fs/cgroup/memory.max ] && [ -r /sys/fs/cgroup/memory.current ]; then
    local limit current
    limit="$(cat /sys/fs/cgroup/memory.max)"
    current="$(cat /sys/fs/cgroup/memory.current)"
    if [ "$limit" != "max" ]; then
      echo $(((limit - current) / 1024 / 1024 / 1024))
      return
    fi
  fi
  awk '/MemAvailable/ {printf "%d", $2 / 1024 / 1024}' /proc/meminfo
}

has_weights() {
  local dir="$1"
  local pattern
  for pattern in "$dir"/*.safetensors "$dir"/pytorch_model*.bin; do
    [ -e "$pattern" ] && return 0
  done
  return 1
}

resolve_num_gpus() {
  if [ "$DEVICE" = "cpu" ]; then
    echo 1
    return
  fi
  local count
  count="$("$PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())')"
  if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" = "auto" ]; then
    NUM_GPUS="$count"
  fi
  [ "$NUM_GPUS" -ge 1 ] || die "no visible GPU; set DEVICE=cpu for a smoke test"
  [ "$NUM_GPUS" -le "$count" ] || die "NUM_GPUS=$NUM_GPUS but torch sees $count GPU(s)"
  echo "$NUM_GPUS"
}

stage_sft() {
  if [ "$SFT_USE_LORA" = "1" ]; then
    if [ -f "$SFT_ADAPTER/adapter_config.json" ] && [ "$FORCE_SFT" != "1" ]; then
      note "SFT adapter already exists: $SFT_ADAPTER (set FORCE_SFT=1 to retrain)"
      return
    fi
    note "training SFT adapter -> $SFT_ADAPTER"
    RUN_NAME="$SFT_RUN_NAME" MODALS=code USE_LORA=1 PYTHON_BIN="$PYTHON_BIN" \
      bash "$ROOT/train.sh"
    [ -f "$SFT_ADAPTER/adapter_config.json" ] \
      || die "SFT finished but no adapter was written to $SFT_ADAPTER"
    return
  fi

  if [ -f "$SFT_FULL/config.json" ] && has_weights "$SFT_FULL" && [ "$FORCE_SFT" != "1" ]; then
    note "full SFT model already exists: $SFT_FULL (set FORCE_SFT=1 to retrain)"
    return
  fi
  note "training full-parameter SFT model -> $SFT_FULL"
  RUN_NAME="$SFT_RUN_NAME" MODALS=code USE_LORA=0 PYTHON_BIN="$PYTHON_BIN" \
    bash "$ROOT/train.sh"
  [ -f "$SFT_FULL/config.json" ] && has_weights "$SFT_FULL" \
    || die "SFT finished but no full model was written to $SFT_FULL"
}

stage_prepare() {
  if [ "$SFT_USE_LORA" = "0" ]; then
    if [ -f "$SFT_MODEL/config.json" ] && has_weights "$SFT_MODEL"; then
      note "full SFT model already exists: $SFT_MODEL"
      return
    fi
    if [ "$RUN_SFT" = "1" ]; then
      stage_sft
    else
      die "full SFT model not found: $SFT_MODEL (set RUN_SFT=1 to train it)"
    fi
    if [ -f "$SFT_MODEL/config.json" ] && has_weights "$SFT_MODEL"; then
      return
    fi
    die "full SFT model is incomplete at $SFT_MODEL"
  fi

  # A complete merged checkpoint can be reused directly, even when the
  # original LoRA adapter is no longer around.
  if [ -f "$SFT_MODEL/config.json" ] && has_weights "$SFT_MODEL"; then
    note "merged SFT model already exists: $SFT_MODEL"
    return
  fi
  if [ -f "$SFT_MODEL/config.json" ]; then
    die "incomplete merged checkpoint at $SFT_MODEL (config without weights); remove it or set SFT_MODEL=..."
  fi

  if [ "$RUN_SFT" = "1" ]; then
    stage_sft
  elif [ ! -f "$SFT_ADAPTER/adapter_config.json" ]; then
    die "SFT adapter not found: $SFT_ADAPTER (set RUN_SFT=1 to train it)"
  fi

  local memory_gb
  memory_gb="$(available_memory_gb)"
  if [ "${memory_gb:-0}" -lt 24 ]; then
    die "merging the 6.7B SFT adapter needs about 24 GB of RAM, but only ${memory_gb} GB are available here. Run STAGE=prepare on the GPU host, or point SFT_MODEL at an existing merged checkpoint."
  fi

  note "merging SFT adapter into $SFT_MODEL"
  "$PYTHON_BIN" "$ROOT/compare_baseline/common/merge_sft.py" \
    --base_path "$BASE_MODEL" \
    --adapter_path "$SFT_ADAPTER" \
    --output "$SFT_MODEL" \
    --dtype bfloat16
  has_weights "$SFT_MODEL" || die "merge did not produce weights in $SFT_MODEL"
}

stage_evaluate() {
  stage_prepare
  [ -f "$DATA_PATH" ] || die "evaluation data not found: $DATA_PATH"
  local gpus=""
  gpus="$(resolve_num_gpus)" || die "could not resolve the GPU count"
  [ -n "$gpus" ] || die "could not resolve the GPU count"

  note "CodeBLEU scoring with $gpus process(es)"
  MODEL_PATH="$SFT_MODEL" \
  DATA_PATH="$DATA_PATH" \
  OUTPUT_DIR="$EVAL_DIR" \
  LOG_DIR="$LOG_ROOT/eval" \
  NUM_GPUS="$gpus" \
  DEVICE="$DEVICE" \
  PER_CATEGORY_LIMIT="$PER_CATEGORY_LIMIT" \
  LIMIT="$LIMIT" \
  MAX_NEW_TOKENS="$MAX_NEW_TOKENS_EVAL" \
  MAX_LENGTH="$MAX_LENGTH_EVAL" \
  EVAL_BATCH_SIZE="$EVAL_BATCH_SIZE" \
  SAMPLE_SEED="$SAMPLE_SEED" \
  AUTO_MERGE=0 \
    bash "$ROOT/src/ours/run_eval_cb.sh"

  "$PYTHON_BIN" "$ROOT/src/ours/merge_final_results.py" \
    --output_dir "$EVAL_DIR" \
    --world_size "$gpus"
}

stage_merge() {
  local merge_args=(--output_dir "$EVAL_DIR")
  if [ -n "$NUM_GPUS" ] && [ "$NUM_GPUS" != "auto" ]; then
    merge_args+=(--world_size "$NUM_GPUS")
  fi
  "$PYTHON_BIN" "$ROOT/src/ours/merge_final_results.py" "${merge_args[@]}"
}

stage_sample() {
  [ -f "$EVAL_DIR/merged_results.jsonl" ] \
    || die "missing $EVAL_DIR/merged_results.jsonl; run STAGE=evaluate first"
  note "weighted sampling $SAMPLE_COUNT rows (seed=$SAMPLE_SEED temp=$SAMPLE_TEMP)"
  "$PYTHON_BIN" "$ROOT/src/ours/weighted_sampling.py" \
    --input "$EVAL_DIR/merged_results.jsonl" \
    --output "$SAMPLED_DATA" \
    --count "$SAMPLE_COUNT" \
    --temp "$SAMPLE_TEMP" \
    --seed "$SAMPLE_SEED"
}

stage_train() {
  stage_prepare
  if [ ! -s "$SAMPLED_DATA" ]; then
    if [ -f "$EVAL_DIR/merged_results.jsonl" ]; then
      stage_sample
    else
      die "missing training data $SAMPLED_DATA; run STAGE=evaluate first"
    fi
  fi
  local gpus=""
  gpus="$(resolve_num_gpus)" || die "could not resolve the GPU count"
  [ -n "$gpus" ] || die "could not resolve the GPU count"

  note "online hierarchical DPO with diff-mask on $gpus GPU(s)"
  SFT_MODEL_PATH="$SFT_MODEL" \
  DATA_PATH="$SAMPLED_DATA" \
  OUTPUT_DIR="$DPO_OUTPUT" \
  LOG_DIR="$LOG_ROOT/train" \
  NUM_GPUS="$gpus" \
  PYTHON_BIN="$PYTHON_BIN" \
    bash "$ROOT/src/ours/train_masked_dpo_online_cg.sh"
}

if [ "$#" -gt 0 ]; then
  case "$1" in
    -h|--help|help) usage; exit 0 ;;
    *) STAGE="$1" ;;
  esac
fi

case "$STAGE" in
  -h|--help|help)
    usage
    exit 0
    ;;
  all)
    stage_prepare
    stage_evaluate
    stage_sample
    stage_train
    ;;
  sft) stage_sft ;;
  prepare) stage_prepare ;;
  data)
    stage_evaluate
    stage_sample
    ;;
  evaluate) stage_evaluate ;;
  merge) stage_merge ;;
  sample) stage_sample ;;
  train) stage_train ;;
  *)
    usage >&2
    die "unknown STAGE=$STAGE"
    ;;
esac

echo
echo "============================================================"
echo "Ours pipeline stage '$STAGE' finished"
echo "  SFT model    : $SFT_MODEL"
echo "  scores       : $EVAL_DIR/merged_results.jsonl"
echo "  sampled data : $SAMPLED_DATA"
echo "  DPO output   : $DPO_OUTPUT"
echo "  logs         : $LOG_ROOT"
echo "============================================================"
