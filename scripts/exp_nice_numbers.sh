#!/bin/bash
# Section 3.2: The Benefit of Nice Numbers
# Changed variable: vocab_size (50257 vs 50304)
# Fixed: seed, batch_size, all other hyperparameters identical
#
# nanoGPT defaults to vocab_size=50304 (nice number).
# We test against 50257 (original GPT-2, not aligned to 64).
# Since vocab_size is set in model.py GPTConfig and derived from data,
# we override it via a config file.

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=100 --eval_interval=50 --log_interval=10 --compile=False --wandb_log=False"

echo "============================================"
echo "  Experiment 3.2: Nice Numbers (vocab_size)"
echo "  Changed variable: vocab_size"
echo "============================================"

# Create temporary config files for vocab_size override
cat > /tmp/config_vocab_50257.py << 'EOF'
# Override vocab_size to original GPT-2 (not nice)
vocab_size = 50257
EOF

cat > /tmp/config_vocab_50304.py << 'EOF'
# Override vocab_size to nice number (multiple of 64)
vocab_size = 50304
EOF

echo ""
echo "--- Run A: vocab_size=50257 (NOT nice) ---"
python train.py /tmp/config_vocab_50257.py $COMMON --out_dir=out-exp-3.2-bad 2>&1 | tee /tmp/exp_3.2_bad.log

echo ""
echo "--- Run B: vocab_size=50304 (nice, multiple of 64) ---"
python train.py /tmp/config_vocab_50304.py $COMMON --out_dir=out-exp-3.2-nice 2>&1 | tee /tmp/exp_3.2_nice.log

echo ""
echo "============================================"
echo "  Results Summary"
echo "============================================"
echo "vocab_size=50257 (NOT aligned) — time per iteration:"
grep "^iter" /tmp/exp_3.2_bad.log | tail -5
echo ""
echo "vocab_size=50304 (aligned to 64) — time per iteration:"
grep "^iter" /tmp/exp_3.2_nice.log | tail -5
echo ""
echo "Take a screenshot of this output for Section 3.2."
