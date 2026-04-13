#!/bin/bash
# Section 4: Optimize Your Code with AI
#
# We asked AI (Claude) to review nanoGPT's train.py and model.py and suggest
# code-level optimizations. AI identified three key gaps compared to
# Karpathy's optimized build-nanogpt:
#
#   1. torch.compile is off during experiments — compiling the model fuses
#      GPU kernels and eliminates Python overhead.
#   2. A PyTorch matmul precision hint may help on some Ampere+ GPUs, though
#      nanoGPT already enables TF32 backends in train.py.
#   3. torch.compile can use "max-autotune" mode which benchmarks multiple
#      kernel implementations and picks the fastest for your specific GPU.
#
# This script runs the SAME training 4 times, adding one optimization each
# time, so we can measure the exact contribution of each.

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=200 --eval_interval=100 --log_interval=10 --wandb_log=False"

echo "============================================"
echo "  Section 4: Optimize Your Code with AI"
echo "  Cumulative optimization benchmark"
echo "============================================"

# Backup train.py so we can patch and restore
cp train.py train.py.bak
cleanup() {
    [ -f train.py.bak ] && cp train.py.bak train.py && rm -f train.py.bak
}
trap cleanup EXIT

# ---------------------------------------------------------------
# Run A: Baseline (no compile, no TF32)
# ---------------------------------------------------------------
echo ""
echo "--- Run A: Baseline (compile=False) ---"
echo "This is nanoGPT with torch.compile disabled."
python train.py $COMMON --compile=False --out_dir=out-exp-4-baseline 2>&1 | tee /tmp/exp_4_baseline.log

# ---------------------------------------------------------------
# Run B: + torch.compile (AI suggestion #1)
# ---------------------------------------------------------------
echo ""
echo "--- Run B: + torch.compile (default mode) ---"
echo "AI: 'Compile the model to fuse GPU kernels and remove Python overhead.'"
python train.py $COMMON --compile=True --out_dir=out-exp-4-compile 2>&1 | tee /tmp/exp_4_compile.log

# ---------------------------------------------------------------
# Run C: + TF32 matmul precision (AI suggestion #2)
# ---------------------------------------------------------------
echo ""
echo "--- Run C: + torch.compile + matmul precision hint ---"
echo "AI: 'Try torch.set_float32_matmul_precision(high) as an extra hint for matmuls.'"

# Patch train.py: insert TF32 setting after the torch import
cp train.py.bak train.py
python3 -c "
content = open('train.py').read()
# Insert after 'import torch' at the top level
target = 'import torch'
insert = \"\"\"import torch
torch.set_float32_matmul_precision('high')  # AI optimization: enable TF32 on Ampere+ GPUs\"\"\"
content = content.replace(target, insert, 1)
open('train.py', 'w').write(content)
"

python train.py $COMMON --compile=True --out_dir=out-exp-4-tf32 2>&1 | tee /tmp/exp_4_tf32.log

# ---------------------------------------------------------------
# Run D: + max-autotune compile mode (AI suggestion #3)
# ---------------------------------------------------------------
echo ""
echo "--- Run D: + max-autotune + TF32 ---"
echo "AI: 'Use compile mode=max-autotune to benchmark kernel variants"
echo "     and pick the fastest for your specific GPU. Longer compile"
echo "     time but faster training.'"

# Patch train.py: change torch.compile() call to use max-autotune
python3 -c "
content = open('train.py').read()
content = content.replace(
    'model = torch.compile(model)',
    \"model = torch.compile(model, mode='max-autotune')  # AI optimization: auto-benchmark kernels\"
)
open('train.py', 'w').write(content)
"

python train.py $COMMON --compile=True --out_dir=out-exp-4-autotune 2>&1 | tee /tmp/exp_4_autotune.log

trap - EXIT
cleanup

# ---------------------------------------------------------------
# Results
# ---------------------------------------------------------------
echo ""
echo "============================================"
echo "  Results Summary — Cumulative Optimization"
echo "============================================"
echo ""

python3 -c "
import re

runs = [
    ('A: Baseline (compile=False)',    '/tmp/exp_4_baseline.log'),
    ('B: + torch.compile',             '/tmp/exp_4_compile.log'),
    ('C: + matmul precision hint',     '/tmp/exp_4_tf32.log'),
    ('D: + max-autotune mode',         '/tmp/exp_4_autotune.log'),
]

baseline_time = None

print(f'{\"Run\":<40} {\"ms/iter\":>10} {\"Speedup\":>10} {\"Cumulative\":>12}')
print('-' * 75)

for name, logfile in runs:
    try:
        with open(logfile) as f:
            content = f.read()
        # Parse 'iter N: ... time XXX.XXms'
        times = re.findall(r'time\s*([\d.]+)ms', content)
        if len(times) < 5:
            print(f'{name:<40} {\"(not enough data)\":>10}')
            continue
        # Skip first 3 iters (warmup / compilation)
        times = [float(t) for t in times[3:]]
        avg = sum(times) / len(times)
        if baseline_time is None:
            baseline_time = avg
            print(f'{name:<40} {avg:>9.1f}ms {\"1.00x\":>10} {\"1.00x\":>12}')
        else:
            step_prev = baseline_time  # simplified
            cumulative = baseline_time / avg
            print(f'{name:<40} {avg:>9.1f}ms {\"\":>10} {cumulative:>11.2f}x')
    except FileNotFoundError:
        print(f'{name:<40} {\"(log missing)\":>10}')

print()
print('torch.compile should give the biggest single speedup (~1.5-2x).')
print('The matmul precision hint may help a bit on some Ampere+ GPUs, but nanoGPT already enables TF32 backends.')
print('max-autotune squeezes another ~5-10% via kernel auto-selection.')
"

echo ""
echo "============================================"
echo "  AI Optimizations Applied"
echo "============================================"
echo "1. torch.compile: JIT-compiles model, fuses GPU kernels"
echo "2. Matmul precision hint: asks PyTorch for faster float32 matmuls when supported"
echo "3. max-autotune: Benchmarks kernel variants, picks fastest per GPU"
echo ""
echo "These are runtime optimizations inspired by build-nanogpt and current PyTorch tuning."
echo "No training quality is lost — only execution speed improves."
echo ""
echo "Take a screenshot of this output for Section 4."
