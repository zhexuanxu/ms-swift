#!/usr/bin/env bash
# Production multi-turn embodied VLM SFT recipe for Qwen3.5-4B on RPent compaction-chain
# trajectories (exported via `python -m robots.rl.sft_export --format ms_swift`).
#
# Key invariants enforced by this recipe (and the `rpent-qwen3.5-sft` branch):
#   1. SWIFT_USE_HF_IMAGE_PROCESSOR=1 -> bit-identical image resize/grid/pixels to HF & SGLang RL.
#   2. sequence_parallel_size=4 (MUST be <= num_key_value_heads=4 for Qwen3.5-4B GatedDeltaNet).
#   3. CELOSS_PARALLEL_SIZE=2048 -> prevents 24.4 GiB logits OOM at 65,536 context x 248,320 vocab.
#   4. --lazy_tokenize false + --truncation_strategy delete -> deterministically drops >64K chains
#      instead of silently resampling or truncating assistant/image tokens.
#   5. --preserve_thinking true + --loss_scale default -> matches Qwen3.5 multi-turn thinking format
#      while honoring per-message `loss: false` masks on carried-over compaction prefixes & retries.
#   6. --deepspeed zero2 -> preserves FP32 `linear_attn.A_log` & `norm.weight` stability.
#   7. Saved checkpoints automatically preserve `chat_template.jinja`, `use_cache: true`, and
#      `mtp_num_hidden_layers: 0` (when MTP weights are absent) for seamless RLinf/SGLang handoff.

set -euo pipefail

MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to local Qwen3.5-4B directory}"
DATASET_PATH="${DATASET_PATH:?Set DATASET_PATH to exported ms_swift_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/qwen3_5_4b_rpent_sft}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
SP_SIZE="${SP_SIZE:-4}"
MAX_LENGTH="${MAX_LENGTH:-65536}"
EPOCHS="${EPOCHS:-3}"
LR="${LR:-1e-5}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
SAVE_STEPS="${SAVE_STEPS:-200}"
EVAL_STEPS="${EVAL_STEPS:-200}"
VAL_DATASET="${VAL_DATASET:-}"

if (( SP_SIZE > 4 )); then
    echo "ERROR: Qwen3.5-4B has num_key_value_heads=4; sequence_parallel_size ($SP_SIZE) must be <= 4." >&2
    exit 1
fi

export SWIFT_USE_HF_IMAGE_PROCESSOR=1
export MIN_PIXELS=65536
export MAX_PIXELS=16777216
export CELOSS_PARALLEL_SIZE="${CELOSS_PARALLEL_SIZE:-2048}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EXTRA_ARGS=()
if [[ -n "$VAL_DATASET" ]]; then
    EXTRA_ARGS+=(--val_dataset "$VAL_DATASET" --eval_strategy steps --eval_steps "$EVAL_STEPS")
else
    EXTRA_ARGS+=(--split_dataset_ratio 0.02 --eval_strategy steps --eval_steps "$EVAL_STEPS")
fi

NPROC_PER_NODE="$NPROC_PER_NODE" swift sft \
    --model "$MODEL_PATH" \
    --model_type qwen3_5 \
    --template qwen3_5 \
    --tuner_type full \
    --dataset "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --max_length "$MAX_LENGTH" \
    --truncation_strategy delete \
    --lazy_tokenize false \
    --loss_scale default \
    --preserve_thinking true \
    --freeze_vit true \
    --freeze_aligner true \
    --sequence_parallel_size "$SP_SIZE" \
    --deepspeed zero2 \
    --gradient_checkpointing true \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --num_train_epochs "$EPOCHS" \
    --learning_rate "$LR" \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --save_strategy steps \
    --save_steps "$SAVE_STEPS" \
    --save_total_limit 5 \
    --logging_steps 5 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --report_to tensorboard \
    "${EXTRA_ARGS[@]}" \
    "$@"
