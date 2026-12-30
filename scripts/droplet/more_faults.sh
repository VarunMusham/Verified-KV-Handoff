#!/bin/bash
# Fixed limits on the remaining formats and long prompts, then many more computation faults with a new seed.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
Q=Qwen/Qwen2.5-7B M=mistralai/Mistral-7B-v0.1 F=tiiuae/Falcon3-7B-Base
cov() { echo "== $(date -u +%T) $*"; timeout -k 10 1500 python -u experiments/coverage/coverage.py --limits 8 12 --seqs 30 --model "$@" 2>&1 | grep -v -i -E "warning|deprecated"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"
  cov $Q --trials 2000 --batch 64 --format MXFP6
  cov $Q --trials 2000 --batch 64 --format MXFP4
  cov $Q --trials 2000 --batch 32 --prompt 2048 --seqs 16                   # the text holds 33 prompts this long
  for m in $Q $M $F; do cov $m --trials 15000 --batch 64 --stage compute --seed 1; done
  echo "MORE_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/more_$(date -u +%Y%m%d_%H%M).txt
