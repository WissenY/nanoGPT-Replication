#!/bin/bash
# Section 2: Preparation
# Run this on your cloud GPU server to clone repo, install deps, prepare data, and smoke test.

set -e

echo "=== Step 1: Install dependencies ==="
# On RunPod/cloud with pre-installed PyTorch, skip venv creation
if [ -d "venv" ]; then
    source venv/bin/activate
elif python3 -c "import torch" 2>/dev/null; then
    echo "PyTorch already available (cloud environment), skipping venv."
else
    echo "Creating Python virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
fi
pip install -q tiktoken datasets tqdm numpy transformers

echo ""
echo "=== Step 2: Prepare OpenWebText data ==="
cd nanoGPT
if [ -f "data/openwebtext/train.bin" ]; then
    echo "OpenWebText data already prepared."
    ls -lh data/openwebtext/train.bin data/openwebtext/val.bin
else
    echo "Downloading and tokenizing OpenWebText (this takes a while)..."
    python data/openwebtext/prepare.py
fi

echo ""
echo "=== Step 3: Smoke test (50 iterations) ==="
echo "Running a quick training to verify everything works..."
python train.py \
    --batch_size=4 \
    --gradient_accumulation_steps=1 \
    --max_iters=50 \
    --eval_interval=25 \
    --log_interval=5 \
    --compile=False \
    --out_dir=out-smoke-test \
    --wandb_log=False

echo ""
echo "=== Smoke test passed! ==="
echo "Take a screenshot of the output above for Section 2."
echo ""
echo "Next step: Run start_long_run.sh to begin the full training."
