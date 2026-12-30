#!/bin/bash
# The chain experiment on five models, one after the other. Needs data/prompts.json (data/build_prompts.py) and the models.
. /root/kvwitness/scripts/droplet/env.sh; mkdir -p results/logs; export GPU_SHARE=${GPU_SHARE:-0.6}
{ for m in "Qwen/Qwen2.5-7B" "Qwen/Qwen3-8B" "mistralai/Mistral-7B-v0.1" "tiiuae/Falcon3-7B-Base" "Qwen/Qwen2.5-14B --groups 3"; do echo "== $(date -u +%T) $m"; python -u experiments/chain/chain.py --model $m || echo "STEP_FAILED: $m"; done
  echo "ALL_CHAIN_DONE $(date -u +%T)"; } 2>&1 | grep --line-buffered -vE "Loading|deprec|forward_call" | tee results/logs/chain_$(date -u +%Y%m%d_%H%M).txt
