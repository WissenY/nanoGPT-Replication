#!/bin/bash
# Section 3.7: Initialization
# Changed variable: weight initialization in model.py _init_weights()
# Fixed: seed, all other hyperparameters identical
# Run for 200 iterations to observe convergence behavior

set -e
set -o pipefail
cd nanoGPT

COMMON="--seed=1337 --batch_size=8 --gradient_accumulation_steps=1 --max_iters=200 --eval_interval=100 --log_interval=10 --compile=False --wandb_log=False"

echo "============================================"
echo "  Experiment 3.7: Weight Initialization"
echo "  Changed variable: _init_weights() in model.py"
echo "============================================"

# Backup original model.py
cp model.py model.py.bak
cleanup() {
    [ -f model.py.bak ] && cp model.py.bak model.py && rm -f model.py.bak
}
trap cleanup EXIT

# --- Run A: Default GPT-2 init (normal, std=0.02) ---
echo ""
echo "--- Run A: Default GPT-2 init (std=0.02) ---"
cp model.py.bak model.py
python train.py $COMMON --out_dir=out-exp-3.7-default 2>&1 | tee /tmp/exp_3.7_default.log

# --- Run B: Xavier uniform ---
echo ""
echo "--- Run B: Xavier Uniform init ---"
cp model.py.bak model.py
# Patch _init_weights to use Xavier
python -c "
content = open('model.py').read()
old = '''    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)'''
new = '''    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.xavier_uniform_(module.weight)'''
content = content.replace(old, new)
open('model.py', 'w').write(content)
"
python train.py $COMMON --out_dir=out-exp-3.7-xavier 2>&1 | tee /tmp/exp_3.7_xavier.log

# --- Run C: Large random init (std=0.5) ---
echo ""
echo "--- Run C: Large Random init (std=0.5) ---"
cp model.py.bak model.py
# Patch _init_weights to use large std
python -c "
content = open('model.py').read()
content = content.replace('std=0.02)', 'std=0.5)')
open('model.py', 'w').write(content)
"
python train.py $COMMON --out_dir=out-exp-3.7-large 2>&1 | tee /tmp/exp_3.7_large.log

# Restore original
trap - EXIT
cleanup

echo ""
echo "============================================"
echo "  Results Summary — Loss Curves"
echo "============================================"
echo "Default init (std=0.02):"
grep "^iter" /tmp/exp_3.7_default.log
echo ""
echo "Xavier Uniform:"
grep "^iter" /tmp/exp_3.7_xavier.log
echo ""
echo "Large Random (std=0.5):"
grep "^iter" /tmp/exp_3.7_large.log
echo ""
echo "Default GPT-2 init should converge well."
echo "Xavier should be comparable."
echo "Large random should converge slowly or show unstable loss."
echo ""
echo "Take a screenshot of this output for Section 3.7."
