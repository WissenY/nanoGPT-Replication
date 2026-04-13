#!/bin/bash
# Section 3.3: Reinvention of Wheels (Flash Attention)
# Changed variable: attention implementation (manual vs Flash)
# Fixed: seed, batch_size, all other hyperparameters identical
#
# Strategy: We modify model.py to force manual attention, then restore Flash.
# nanoGPT already has both paths — Flash is used when self.flash=True.

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=100 --eval_interval=50 --log_interval=10 --compile=False --wandb_log=False"

echo "============================================"
echo "  Experiment 3.3: Flash Attention vs Manual"
echo "  Changed variable: attention implementation"
echo "============================================"

# Backup original model.py
cp model.py model.py.bak
cleanup() {
    [ -f model.py.bak ] && cp model.py.bak model.py && rm -f model.py.bak
}
trap cleanup EXIT

echo ""
echo "--- Run A: Manual Attention (forced) ---"
# Force manual attention by patching the flash flag
sed 's/self.flash = hasattr(torch.nn.functional, '\''scaled_dot_product_attention'\'')/self.flash = False/' model.py.bak > model.py

python train.py $COMMON --out_dir=out-exp-3.3-manual 2>&1 | tee /tmp/exp_3.3_manual.log

# Report peak memory
python -c "
import torch
if torch.cuda.is_available():
    # Memory was tracked during training; report what we can
    print('(Memory info is in the training logs above)')
"

echo ""
echo "--- Run B: Flash Attention (PyTorch built-in) ---"
# Restore original model.py (Flash enabled by default)
cp model.py.bak model.py

python train.py $COMMON --out_dir=out-exp-3.3-flash 2>&1 | tee /tmp/exp_3.3_flash.log

echo ""
echo "============================================"
echo "  Results Summary"
echo "============================================"
echo "Manual attention — time per iteration:"
grep "^iter" /tmp/exp_3.3_manual.log | tail -5
echo ""
echo "Flash Attention — time per iteration:"
grep "^iter" /tmp/exp_3.3_flash.log | tail -5
echo ""
echo "Take a screenshot of this output for Section 3.3."
echo ""
echo "NOTE: Also compare GPU memory usage from nvidia-smi during each run."
echo "You should see Flash Attention using significantly less memory."

trap - EXIT
cleanup
