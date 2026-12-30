#!/bin/bash
# One fixed pair of alarm limits for every model: clean scores on unfamiliar inputs, then fault coverage.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
Q=Qwen/Qwen2.5-7B M=mistralai/Mistral-7B-v0.1 F=tiiuae/Falcon3-7B-Base B=Qwen/Qwen2.5-14B
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1500 python -u "$@" 2>&1 | grep -v -i -E "warning|deprecated"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"
  for m in $Q $M $F; do run experiments/coverage/clean_scores.py --model $m; done
  run experiments/coverage/clean_scores.py --model $B --batch 16
  for m in $Q $M $F; do run experiments/coverage/coverage.py --model $m --trials 5000 --seqs 30 --batch 64 --limits 8 12; done
  run experiments/coverage/coverage.py --model $B --trials 2000 --batch 32 --limits 8 12
  echo "FIXED_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/fixed_$(date -u +%Y%m%d_%H%M).txt
