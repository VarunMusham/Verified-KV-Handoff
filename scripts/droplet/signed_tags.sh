#!/bin/bash
# Simple checks against the tag on the same faults, faults after the digest, shorter faults, and the cost of recomputing.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
Q=Qwen/Qwen2.5-7B M=mistralai/Mistral-7B-v0.1 F=tiiuae/Falcon3-7B-Base B=Qwen/Qwen2.5-14B
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1500 python -u "$@" 2>&1 | grep -v -i -E "warning|deprecated"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
cov() { run experiments/coverage/coverage.py --baselines --limits 8 12 --seqs 30 --trials 5000 --batch 64 --model "$@"; }
{
  echo "commit $(cat COMMIT)"
  for m in $Q $M $F $B; do run experiments/baselines/recompute_cost.py --model $m; done
  for m in $Q $M $F $B; do cov $m --stage compute; cov $m --stage receive; done
  for s in 1 4; do cov $Q --stage compute --span $s; done
  echo "BASELINES_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/baselines_$(date -u +%Y%m%d_%H%M).txt
