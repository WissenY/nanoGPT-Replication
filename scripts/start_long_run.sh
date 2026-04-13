#!/bin/bash
# Section 5 (start early): Kick off the long background training run.
# Run this IMMEDIATELY after smoke test succeeds.
# This trains in the background while you do Section 3 experiments.
#
# Adjust NUM_GPUS to match your cloud instance.
# Single GPU: use plain python. Multi-GPU: use torchrun.
#
# IMPORTANT: Run inside tmux or screen so training survives SSH disconnects!
#   tmux new -s training
#   bash scripts/start_long_run.sh
#   # Detach with: Ctrl+B, then D
#   # Reattach with: tmux attach -t training

set -e
cd nanoGPT

# Activate venv if it exists
[ -f ../venv/bin/activate ] && source ../venv/bin/activate

# --- Configuration: override via environment variables if needed ---
OUT_DIR="out-gpt2-final"
TARGET_TOKENS_PER_ITER="${TARGET_TOKENS_PER_ITER:-491520}"
MAX_ITERS="${MAX_ITERS:-50000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"
EVAL_ITERS="${EVAL_ITERS:-50}"
LOG_INTERVAL="${LOG_INTERVAL:-1}"       # 1 = print every iter (~1 line/sec at ~1 sec/iter)
COMPILE_MODE="${COMPILE_MODE:-max-autotune}"  # exp4 Run D: +5% over default torch.compile

# --- Auto-detect GPU count / VRAM and set sensible defaults ---
DETECTED_GPUS=$(python3 -c "
import torch
if torch.cuda.is_available():
    print(torch.cuda.device_count())
else:
    print(0)
" 2>/dev/null || echo 0)
NUM_GPUS="${NUM_GPUS:-$DETECTED_GPUS}"

VRAM_GB=$(python3 -c "
import torch
if torch.cuda.is_available():
    print(int(torch.cuda.get_device_properties(0).total_memory / 1e9))
else:
    print(0)
" 2>/dev/null || echo 0)

if [ "$NUM_GPUS" -lt 1 ]; then
    echo "ERROR: No CUDA GPUs detected."
    exit 1
fi

if [ "$VRAM_GB" -ge 70 ]; then
    # 70-80 GB: H100 80GB, A100 80GB — larger micro-batch saturates the GPU.
    BATCH_SIZE=64
    GRAD_ACCUM_1GPU=2
elif [ "$VRAM_GB" -ge 40 ]; then
    # 40-69 GB: A100 40GB, RTX 6000 Ada 48GB, L40S, etc.
    BATCH_SIZE=32
    GRAD_ACCUM_1GPU=4
elif [ "$VRAM_GB" -ge 20 ]; then
    # 20-39 GB: RTX 3090, RTX 4090, RTX 5090, L4, etc.
    BATCH_SIZE=24
    GRAD_ACCUM_1GPU=5
else
    # <20 GB: T4, V100, RTX A4000, etc.
    BATCH_SIZE=12
    GRAD_ACCUM_1GPU=10
fi

# --- Auto-detect existing checkpoint and resume if found ---
# train.py keeps a primary checkpoint plus a backup copy to reduce the chance
# that one interrupted save wipes out the whole run.
if [ -f "$OUT_DIR/ckpt.pt" ]; then
    INIT_FROM="resume"
    CKPT_SIZE=$(du -h "$OUT_DIR/ckpt.pt" | cut -f1)
    echo "*** Found existing checkpoint at $OUT_DIR/ckpt.pt ($CKPT_SIZE) ***"
    echo "*** Will RESUME training from this checkpoint.                ***"
    echo "*** To start fresh instead, delete $OUT_DIR/ or rename it.    ***"
elif [ -f "$OUT_DIR/ckpt_prev.pt" ]; then
    INIT_FROM="resume"
    CKPT_SIZE=$(du -h "$OUT_DIR/ckpt_prev.pt" | cut -f1)
    echo "*** Found backup checkpoint at $OUT_DIR/ckpt_prev.pt ($CKPT_SIZE) ***"
    echo "*** Will RESUME training and let train.py fall back to it if needed. ***"
else
    INIT_FROM="scratch"
    echo "No existing checkpoint at $OUT_DIR/ckpt.pt — starting from scratch."
fi

echo "=== Starting long GPT-2 124M training run ==="
echo "Output directory: $OUT_DIR"
echo "init_from:        $INIT_FROM"
echo "GPUs:             $NUM_GPUS"
echo "Detected VRAM:    ${VRAM_GB} GB"
echo "Batch size:       $BATCH_SIZE"
echo "Target tokens:    $TARGET_TOKENS_PER_ITER"
echo "max_iters:        $MAX_ITERS"
echo "eval_interval:    $EVAL_INTERVAL"
echo "eval_iters:       $EVAL_ITERS"
echo "TIP: Make sure you're running inside tmux/screen!"

if [ "$NUM_GPUS" -gt 1 ]; then
    # train.py divides gradient_accumulation_steps by WORLD_SIZE internally,
    # so pass the global value here and keep track of the true local accumulation.
    LOCAL_GRAD_ACCUM=$(( TARGET_TOKENS_PER_ITER / (BATCH_SIZE * 1024 * NUM_GPUS) ))
    [ "$LOCAL_GRAD_ACCUM" -lt 1 ] && LOCAL_GRAD_ACCUM=1
    GRAD_ACCUM=$(( LOCAL_GRAD_ACCUM * NUM_GPUS ))
    TOKENS_PER_STEP=$(( LOCAL_GRAD_ACCUM * NUM_GPUS * BATCH_SIZE * 1024 ))
    echo "DDP mode: local_grad_accum=$LOCAL_GRAD_ACCUM, passed_grad_accum=$GRAD_ACCUM, tokens/step=$TOKENS_PER_STEP"
    torchrun --standalone --nproc_per_node=$NUM_GPUS train.py \
        --init_from=$INIT_FROM \
        --out_dir=$OUT_DIR \
        --batch_size=$BATCH_SIZE \
        --gradient_accumulation_steps=$GRAD_ACCUM \
        --max_iters=$MAX_ITERS \
        --lr_decay_iters=$MAX_ITERS \
        --eval_interval=$EVAL_INTERVAL \
        --eval_iters=$EVAL_ITERS \
        --log_interval=$LOG_INTERVAL \
        --compile=True \
        --compile_mode=$COMPILE_MODE \
        --wandb_log=False
else
    # Single GPU
    TOKENS_PER_STEP=$((BATCH_SIZE * GRAD_ACCUM_1GPU * 1024))
    echo "Single GPU mode: grad_accum=$GRAD_ACCUM_1GPU, tokens/step=$TOKENS_PER_STEP"
    python train.py \
        --init_from=$INIT_FROM \
        --out_dir=$OUT_DIR \
        --batch_size=$BATCH_SIZE \
        --gradient_accumulation_steps=$GRAD_ACCUM_1GPU \
        --max_iters=$MAX_ITERS \
        --lr_decay_iters=$MAX_ITERS \
        --eval_interval=$EVAL_INTERVAL \
        --eval_iters=$EVAL_ITERS \
        --log_interval=$LOG_INTERVAL \
        --compile=True \
        --compile_mode=$COMPILE_MODE \
        --wandb_log=False
fi

echo "=== Training complete (or interrupted — checkpoints saved in $OUT_DIR) ==="
echo "To resume after interruption, simply re-run this script — it auto-detects the checkpoint."
echo "To evaluate the trained model, run: bash scripts/evaluate.sh $OUT_DIR"
