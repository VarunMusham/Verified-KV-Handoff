#!/bin/bash
# Long prompts at the fixed limits, then the two-process demo. Nothing else may use the GPU: the demo reports times.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1200 python -u "$@" 2>&1 | grep -v -i -E "warning|deprecated|Loading|return forward|longer than"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"
  run experiments/coverage/coverage.py --limits 8 12 --seqs 16 --trials 2000 --batch 32 --prompt 2048
  for m in Qwen/Qwen2.5-7B mistralai/Mistral-7B-v0.1; do run experiments/demo/handoff_demo.py --compile --requests 100 --model $m; done
  run experiments/coverage/coverage.py --limits 8 12 --seqs 30 --trials 15000 --batch 64 --stage compute --seed 2
  echo "DEMO_RUNS_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/demo_$(date -u +%Y%m%d_%H%M).txt
