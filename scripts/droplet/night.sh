#!/bin/bash
# All runs in one queue: speed and faults inside vLLM, then the chain experiment and clean scores. Usage: night.sh [pid to wait for]
. /root/kvwitness/scripts/droplet/env.sh; mkdir -p results/logs; ALL="Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B"
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 5; done
{ for m in $ALL; do echo "== $(date -u +%T) speed $m"; bash scripts/droplet/serve_speed.sh $m 2048; done
  for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do for t in 512 8192; do echo "== $(date -u +%T) speed $m $t"; bash scripts/droplet/serve_speed.sh $m $t 80; done; done
  for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do echo "== $(date -u +%T) faults $m"; bash scripts/droplet/serve_faults.sh $m; done
  MODELS=${CHAIN:-$ALL} bash scripts/droplet/chain.sh
  for m in $ALL; do echo "== $(date -u +%T) clean $m"; t="1024 4000 8000"; [ $m = mistralai/Mistral-7B-v0.1 ] && t="1024 4000"; python -u experiments/chain/clean.py --model $m --tokens $t || echo "STEP_FAILED clean $m"; done
  echo "NIGHT_DONE $(date -u +%T)"; } 2>&1 | grep --line-buffered -vE "Loading|deprec|forward_call|Token indices" | tee results/logs/night_$(date -u +%Y%m%d_%H%M).txt
