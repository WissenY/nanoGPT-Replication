#!/bin/bash
# Section 5: Evaluate Trained Model
# Reports validation loss and perplexity on OpenWebText val set.

set -e
set -o pipefail
cd nanoGPT

OUT_DIR="${1:-out-gpt2-final}"

echo "============================================"
echo "  Section 5: Model Evaluation"
echo "  Checkpoint dir: $OUT_DIR"
echo "============================================"

if [ ! -f "$OUT_DIR/ckpt.pt" ]; then
    echo "ERROR: No checkpoint found at $OUT_DIR/ckpt.pt"
    echo "Make sure the long training run has saved at least one checkpoint."
    exit 1
fi

echo ""
echo "--- Evaluating on OpenWebText validation set ---"
python train.py \
    --init_from=resume \
    --out_dir=$OUT_DIR \
    --eval_only=True \
    --eval_iters=200 \
    --eval_interval=1 \
    --compile=False \
    --always_save_checkpoint=False \
    --wandb_log=False \
    2>&1 | tee /tmp/exp_5_eval.log

echo ""
echo "--- Computing Perplexity ---"
python -c "
import math
import re

# Parse the val loss from the log
with open('/tmp/exp_5_eval.log') as f:
    content = f.read()

# Look for 'val loss X.XXXX'
match = re.search(r'val loss (\d+\.\d+)', content)
if match:
    val_loss = float(match.group(1))
    perplexity = math.exp(val_loss)
    print(f'')
    print(f'=== Final Results ===')
    print(f'Validation Loss: {val_loss:.4f}')
    print(f'Perplexity:      {perplexity:.2f}')
    print(f'')
    print(f'Reference: GPT-2 124M baseline is ~2.85 val loss (~17.3 perplexity)')
    if val_loss < 3.0:
        print(f'Excellent! Your model is close to the GPT-2 baseline.')
    elif val_loss < 4.0:
        print(f'Good result for a partial training run.')
    else:
        print(f'Model needs more training iterations to reach GPT-2 baseline.')
else:
    print('Could not parse validation loss from log. Check output above.')
"

echo ""
echo "Take a screenshot of this output for Section 5."
