#!/bin/bash
# After repeat.sh: the check of all tokens together, on clean text and on new prompts with new defects. The timing runs last, alone on the GPU.
source "$(dirname "$0")/env.sh"; FIRST=${FIRST:-/root/repeat.out}
run() { echo "== $* $(date -u +%H:%M)"; python -u "$@" 2>&1 | grep -v "Loading\|longer than\|Warning\|warn_once\|forward_call\|deprecated"; [ "${PIPESTATUS[0]}" = 0 ] || echo "FAILED $*"; }
M="Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B"
clean() { for m in $M; do t="1024 4000 8000"; [ $m = mistralai/Mistral-7B-v0.1 ] && t="1024 4000"; run experiments/chain/clean.py --model $m --tokens $t --formats MXINT8 --all-tokens $1; done; }
clean --fresh > /root/clean_fresh.out & a=$!; clean > /root/clean.out & b=$!
until grep -q REPEAT_ALL_DONE $FIRST; do sleep 5; done
for m in $M; do run experiments/repeat/repeat.py --model $m --seed 1 --skip 40; done
wait $a $b
for m in $M; do run experiments/baselines/chain_cost.py --model $m; done
echo LASTING_ALL_DONE
