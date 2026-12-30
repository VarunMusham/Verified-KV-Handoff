#!/bin/bash
# Qwen2.5-14B fault runs. They ran out of GPU memory at batch 64 in signed_tags.sh, so they repeat here with smaller batches.
. /root/kvwitness/scripts/droplet/env.sh
cov() {
  for b in 32 16; do
    echo "== $(date -u +%T) batch $b $*"
    timeout -k 10 2700 python -u experiments/coverage/coverage.py --limits 8 12 --model Qwen/Qwen2.5-14B --seqs 30 --batch $b "$@" 2>&1 | grep -v -i -E "warning|deprecated|return forward"
    [ "${PIPESTATUS[0]}" = 0 ] && return; echo "RETRY_SMALLER"
  done; echo "THIRD_FAILED: $*"
}
{
  cov --trials 5000; cov --trials 5000 --stage receive; cov --trials 15000 --stage compute --seed 1
  echo "THIRD_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/signed3_$(date -u +%Y%m%d_%H%M).txt
