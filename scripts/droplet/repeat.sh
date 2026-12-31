#!/bin/bash
# Defects that repeat, and the cost of guarding each step on its own. Run on the droplet after setup.sh with the same models.
source "$(dirname "$0")/env.sh"; [ -f data/prompts.json ] || { echo "data/prompts.json is missing"; exit 1; }
run() { echo "== $* $(date -u +%H:%M)"; python -u "$@" 2>&1 | grep -v "Loading\|longer than"; [ "${PIPESTATUS[0]}" = 0 ] || echo "FAILED $*"; }
M="Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B"
for m in $M; do run experiments/baselines/chain_cost.py --model $m; done     # timing first, alone on the GPU
for m in $M; do run experiments/repeat/repeat.py --model $m; done
echo REPEAT_ALL_DONE
