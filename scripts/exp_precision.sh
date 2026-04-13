#!/bin/bash
# Section 3.5: Precision Reduction
# Changed variable: dtype (float32 vs bfloat16)
# Fixed: seed, batch_size, all other hyperparameters identical

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=100 --eval_interval=50 --log_interval=10 --compile=False --wandb_log=False"

echo "============================================"
echo "  Experiment 3.5: Precision Reduction"
echo "  Changed variable: dtype"
echo "============================================"

echo ""
echo "--- Run A: float32 (full precision) ---"
python train.py $COMMON --dtype=float32 --out_dir=out-exp-3.5-fp32 2>&1 | tee /tmp/exp_3.5_fp32.log

echo ""
echo "--- Run B: bfloat16 (mixed precision) ---"
python train.py $COMMON --dtype=bfloat16 --out_dir=out-exp-3.5-bf16 2>&1 | tee /tmp/exp_3.5_bf16.log

echo ""
echo "============================================"
echo "  Results Summary"
echo "============================================"
echo "float32 — time per iteration:"
grep "^iter" /tmp/exp_3.5_fp32.log | tail -5
echo ""
echo "bfloat16 — time per iteration:"
grep "^iter" /tmp/exp_3.5_bf16.log | tail -5
echo ""
echo "Compare: time/iter and loss values."
echo "BF16 should be ~2x faster with similar loss."
echo ""
echo "Take a screenshot of this output for Section 3.5."
echo ""
echo "NOTE: BF16 requires Ampere+ GPU (RTX 3090, 4090, 6000 Ada, A100, etc.)"
echo "      On older GPUs (T4, V100), replace --dtype=bfloat16 with --dtype=float16"
