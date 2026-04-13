#!/bin/bash
# Phase 1: Cloud Server Environment Preflight
# Run this FIRST on your cloud GPU server to verify everything is ready.

echo "=========================================="
echo "  PS3 GPT-2 — Environment Preflight Check"
echo "=========================================="

echo ""
echo "--- 0. Instance Info ---"
echo "Hostname: $(hostname)"
echo "OS: $(uname -s -r)"
echo "CPUs: $(nproc)"
echo "RAM: $(free -h 2>/dev/null | awk '/^Mem:/{print $2}' || sysctl -n hw.memsize 2>/dev/null | awk '{printf "%.1f GB\n", $1/1073741824}')"

echo ""
echo "--- 1. GPU Hardware ---"
nvidia-smi 2>/dev/null || echo "ERROR: nvidia-smi not found. No GPU detected. Make sure NVIDIA drivers are installed."

echo ""
echo "--- 2. CUDA Version ---"
nvcc --version 2>/dev/null || echo "WARNING: nvcc not found. Try: sudo apt install nvidia-cuda-toolkit (Ubuntu) or check your cloud image."

echo ""
echo "--- 3. Python & PyTorch ---"
python3 -c "
import sys
print(f'Python: {sys.version}')

import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    print(f'BF16 supported: {torch.cuda.is_bf16_supported()}')
    print(f'Flash Attention available: {hasattr(torch.nn.functional, \"scaled_dot_product_attention\")}')
    print(f'torch.compile available: {hasattr(torch, \"compile\")}')
    fused_available = 'fused' in __import__('inspect').signature(torch.optim.AdamW).parameters
    print(f'Fused AdamW available: {fused_available}')
else:
    print('ERROR: CUDA not available!')
" 2>&1

echo ""
echo "--- 4. Required Python Packages ---"
for pkg in tiktoken datasets tqdm numpy transformers; do
    python3 -c "import $pkg; print(f'$pkg: {$pkg.__version__}')" 2>/dev/null || echo "MISSING: $pkg — run: pip install $pkg"
done

echo ""
echo "--- 5. Storage ---"
echo "Current directory: $(pwd)"
df -h . 2>/dev/null
echo "Available space in current dir:"
du -sh . 2>/dev/null

echo ""
echo "=========================================="
echo "  Preflight complete. Review above output."
echo "=========================================="
