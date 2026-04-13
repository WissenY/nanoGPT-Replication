#!/bin/bash
# Quick single-GPU benchmark for extrapolating long-run training time.
#
# Runs nanoGPT/bench.py with random data (no tokenized dataset required), parses
# the "time per iteration" line, and prints a summary with wall-clock estimates
# scaled to start_long_run.sh's ≥40GB-tier config (batch=32, grad_accum=4).
#
# Usage (from repo root, inside tmux on a RunPod pod):
#   bash scripts/bench_gpu.sh
#
# Expect ~1-2 min of torch.compile warmup followed by a few seconds of measurement.

set -e
cd nanoGPT

[ -f ../venv/bin/activate ] && source ../venv/bin/activate

BLOCK_SIZE=1024

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
VRAM_GB=$(( GPU_VRAM / 1024 ))

# Mirror start_long_run.sh's VRAM tiers so the ETA extrapolates to the real run.
if [ "$VRAM_GB" -ge 70 ]; then
    BATCH_SIZE=64
    GRAD_ACCUM=2
elif [ "$VRAM_GB" -ge 40 ]; then
    BATCH_SIZE=32
    GRAD_ACCUM=4
elif [ "$VRAM_GB" -ge 20 ]; then
    BATCH_SIZE=24
    GRAD_ACCUM=5
else
    BATCH_SIZE=12
    GRAD_ACCUM=10
fi
TOKENS_PER_REAL_ITER=$(( BATCH_SIZE * GRAD_ACCUM * BLOCK_SIZE ))

echo "=== GPU bench: $GPU_NAME (${GPU_VRAM} MiB VRAM) ==="
echo "bench config     : batch_size=$BATCH_SIZE, block_size=$BLOCK_SIZE, real_data=False"
echo "extrapolation to : start_long_run.sh (grad_accum=$GRAD_ACCUM, tokens/iter=$TOKENS_PER_REAL_ITER)"
echo "note             : torch.compile adds ~1-2 min warmup; measurement itself is a few seconds"
echo ""

LOG=/tmp/bench_gpu_$$.log
python bench.py \
    --real_data=False \
    --batch_size=$BATCH_SIZE \
    --block_size=$BLOCK_SIZE 2>&1 | tee "$LOG"

SUMMARY_LINE=$(grep "time per iteration" "$LOG" | tail -1)
if [ -z "$SUMMARY_LINE" ]; then
    echo ""
    echo "ERROR: couldn't find 'time per iteration' line in bench output — see $LOG"
    exit 1
fi

BENCH_MS=$(echo "$SUMMARY_LINE" | sed -E 's/.*time per iteration: ([0-9.]+)ms.*/\1/')
MFU=$(echo "$SUMMARY_LINE" | sed -E 's/.*MFU: ([0-9.]+)%.*/\1/')

read REAL_MS TOK_PER_SEC H_50K H_100K H_200K <<EOF
$(python3 -c "
b=$BENCH_MS; g=$GRAD_ACCUM; t=$TOKENS_PER_REAL_ITER
real_ms = b * g
tok_s   = t * 1000.0 / real_ms
print(f'{real_ms:.1f} {tok_s:.0f} {real_ms*50000/3600000:.2f} {real_ms*100000/3600000:.2f} {real_ms*200000/3600000:.2f}')
")
EOF

echo ""
echo "================ BENCH SUMMARY ================"
printf "GPU                : %s (%s MiB)\n"                     "$GPU_NAME" "$GPU_VRAM"
printf "bench ms/iter      : %s ms  (batch=%d, no grad_accum)\n" "$BENCH_MS" "$BATCH_SIZE"
printf "MFU                : %s %%\n"                            "$MFU"
printf "real ms/iter       : %s ms  (x%d grad_accum, %d tok/iter)\n" "$REAL_MS" "$GRAD_ACCUM" "$TOKENS_PER_REAL_ITER"
printf "throughput         : %s tokens/sec\n"                    "$TOK_PER_SEC"
printf "ETA  50k iters     : %s hours\n"                         "$H_50K"
printf "ETA 100k iters     : %s hours\n"                         "$H_100K"
printf "ETA 200k iters     : %s hours\n"                         "$H_200K"
echo "==============================================="
echo "full log: $LOG"
