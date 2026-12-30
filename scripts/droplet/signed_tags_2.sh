#!/bin/bash
# After signed_tags.sh: long clean prompts, then the demo with every fault type and its timing. Nothing else may use the GPU.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1200 python -u "$@" 2>&1 | grep -v -i -E "warning|deprecated|Loading|return forward|longer than"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"
  run experiments/coverage/clean_scores.py --model Qwen/Qwen2.5-7B --prompt 8192 --batch 4 --batches 25
  run experiments/coverage/clean_scores.py --model mistralai/Mistral-7B-v0.1 --prompt 4000 --batch 8 --batches 25
  run experiments/coverage/clean_scores.py --model tiiuae/Falcon3-7B-Base --prompt 8192 --batch 4 --batches 25
  for m in Qwen/Qwen2.5-7B mistralai/Mistral-7B-v0.1; do
    run experiments/demo/handoff_demo.py --compile --requests 100 --model $m
    for p in 1024 2048; do run experiments/demo/handoff_demo.py --compile --timing --requests 150 --model $m --prompt $p; done
  done
  echo "SECOND_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/signed2_$(date -u +%Y%m%d_%H%M).txt
