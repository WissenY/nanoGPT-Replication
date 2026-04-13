#!/bin/bash
# Section 3.4: Batch Sizes and Learning Rates
# Changed variables: batch_size, learning_rate
# Fixed: seed=1337, gradient_accumulation_steps=1, everything else
# Goal: Show throughput increases with batch size, and LR interacts with batch size

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --gradient_accumulation_steps=1 --max_iters=50 --eval_interval=25 --log_interval=5 --compile=False --wandb_log=False"

# Auto-detect VRAM to set sweep range
VRAM_GB=$(python3 -c "
import torch
if torch.cuda.is_available():
    print(int(torch.cuda.get_device_properties(0).total_memory / 1e9))
else:
    print(0)
" 2>/dev/null || echo 0)

if [ "$VRAM_GB" -ge 40 ]; then
    BATCH_SIZES="2 4 8 12 16 24 32 48"
elif [ "$VRAM_GB" -ge 20 ]; then
    BATCH_SIZES="2 4 8 12 16 24 32"
else
    BATCH_SIZES="2 4 8 12 16 32"
fi

echo "============================================"
echo "  Experiment 3.4: Batch Sizes & Learning Rates"
echo "  Changed variables: batch_size, learning_rate"
echo "  VRAM: ${VRAM_GB} GB"
echo "============================================"

# --- Part A: Batch Size Sweep (fixed LR=6e-4) ---
echo ""
echo "=== Part A: Batch Size Sweep (LR=6e-4 fixed) ==="
echo "Testing: $BATCH_SIZES"

for BS in $BATCH_SIZES; do
    echo ""
    echo "--- Batch size = $BS ---"
    if ! python train.py $COMMON --learning_rate=6e-4 --batch_size=$BS --out_dir=out-exp-3.4a-bs$BS 2>&1 | tee /tmp/exp_3.4a_bs${BS}.log; then
        echo "OOM or error at batch_size=$BS — stopping sweep."
        break
    fi
done

# --- Part B: Learning Rate Sweep (fixed batch_size=8) ---
echo ""
echo "=== Part B: Learning Rate Sweep (batch_size=8 fixed) ==="

for LR in 1e-4 3e-4 6e-4 1e-3 3e-3; do
    echo ""
    echo "--- Learning rate = $LR ---"
    python train.py $COMMON --batch_size=8 --learning_rate=$LR --out_dir=out-exp-3.4b-lr$LR 2>&1 | tee /tmp/exp_3.4b_lr${LR}.log
done

# --- Results ---
echo ""
echo "============================================"
echo "  Results Summary — Part A: Batch Sizes"
echo "============================================"
for BS in $BATCH_SIZES; do
    if [ -f /tmp/exp_3.4a_bs${BS}.log ]; then
        echo ""
        echo "batch_size=$BS:"
        grep "tokens per iteration" /tmp/exp_3.4a_bs${BS}.log
        grep "^iter" /tmp/exp_3.4a_bs${BS}.log | tail -3
    fi
done

echo ""
echo "============================================"
echo "  Results Summary — Part B: Learning Rates"
echo "============================================"
for LR in 1e-4 3e-4 6e-4 1e-3 3e-3; do
    if [ -f /tmp/exp_3.4b_lr${LR}.log ]; then
        echo ""
        echo "learning_rate=$LR:"
        grep "^iter" /tmp/exp_3.4b_lr${LR}.log | tail -3
    fi
done
echo ""
echo "Expected: larger batch = higher throughput (tokens/sec)."
echo "Expected: LR too small = slow convergence, LR too large = unstable loss."
echo ""
echo "Take a screenshot of this output for Section 3.4."
