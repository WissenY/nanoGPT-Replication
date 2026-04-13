#!/bin/bash
# Section 3.6: Learning Rate Scheduler
# Changed variable: decay_lr (False=constant LR vs True=cosine+warmup)
# Fixed: learning_rate=6e-4, seed, all other hyperparameters identical
# Run for 500 iterations to see difference in loss curves

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=500 --eval_interval=100 --log_interval=25 --compile=False --wandb_log=False --learning_rate=6e-4"

echo "============================================"
echo "  Experiment 3.6: Learning Rate Scheduler"
echo "  Changed variable: decay_lr"
echo "  Fixed: base LR=6e-4"
echo "============================================"

echo ""
echo "--- Run A: Constant LR (no scheduler) ---"
python train.py $COMMON --decay_lr=False --out_dir=out-exp-3.6-constant 2>&1 | tee /tmp/exp_3.6_constant.log

echo ""
echo "--- Run B: Cosine Decay with Warmup (default) ---"
python train.py $COMMON --decay_lr=True --warmup_iters=100 --lr_decay_iters=500 --min_lr=6e-5 --out_dir=out-exp-3.6-cosine 2>&1 | tee /tmp/exp_3.6_cosine.log

echo ""
echo "============================================"
echo "  Results Summary — Validation Loss"
echo "============================================"
echo "Constant LR:"
grep "^step" /tmp/exp_3.6_constant.log
echo ""
echo "Cosine Decay + Warmup:"
grep "^step" /tmp/exp_3.6_cosine.log
echo ""
echo "The cosine schedule should show lower validation loss."
echo "Take a screenshot of this output for Section 3.6."
