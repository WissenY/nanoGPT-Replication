#!/bin/bash
# Section 3.1: GPU vs. CPU
# Changed variable: device (cpu vs cuda)
# Fixed: seed=42, max_iters=20, batch_size=4, compile=False, everything else default

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=4 --gradient_accumulation_steps=1 --max_iters=20 --eval_interval=10 --log_interval=1 --compile=False --wandb_log=False --out_dir=out-exp-3.1"

echo "============================================"
echo "  Experiment 3.1: GPU vs. CPU"
echo "  Changed variable: device"
echo "============================================"

echo ""
echo "--- Run A: CPU ---"
echo "Start time: $(date)"
python train.py --device=cpu $COMMON 2>&1 | tee /tmp/exp_3.1_cpu.log
echo "End time: $(date)"

echo ""
echo "--- Run B: GPU (CUDA) ---"
echo "Start time: $(date)"
python train.py --device=cuda $COMMON 2>&1 | tee /tmp/exp_3.1_gpu.log
echo "End time: $(date)"

echo ""
echo "============================================"
echo "  Results Summary"
echo "============================================"
echo "CPU time per iteration:"
grep "^iter" /tmp/exp_3.1_cpu.log | tail -5
echo ""
echo "GPU time per iteration:"
grep "^iter" /tmp/exp_3.1_gpu.log | tail -5
echo ""
echo "Take a screenshot of this output for Section 3.1."
