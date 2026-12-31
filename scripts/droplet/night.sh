#!/bin/bash
# All runs in one queue. Usage: night.sh [pid to wait for]
# STEPS picks some of: speed and faults (inside vLLM), chain (the main experiment), clean (scores without faults), format (effect of each MX format)
. ${DIR:-/root/kvwitness}/scripts/droplet/env.sh; mkdir -p results/logs; ALL="Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B"; TWO="Qwen/Qwen2.5-7B Qwen/Qwen3-8B"
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 5; done
say() { echo "== $(date -u +%T) $*"; }
speed() { for m in $ALL; do say speed $m; bash scripts/droplet/serve_speed.sh $m 2048; done; for m in $TWO; do for t in 512 8192; do say speed $m $t; bash scripts/droplet/serve_speed.sh $m $t 80; done; done; }
faults() { for m in $TWO; do say faults $m; bash scripts/droplet/serve_faults.sh $m; done; }
chain() { MODELS=${CHAIN:-$ALL} bash scripts/droplet/chain.sh; }
clean() { for m in $ALL; do say clean $m; t="1024 4000 8000"; [ $m = mistralai/Mistral-7B-v0.1 ] && t="1024 4000"; python -u experiments/chain/clean.py --model $m --tokens $t || echo "STEP_FAILED clean $m"; done; }
format() { for m in $ALL; do say format $m; python -u experiments/format/quality.py --model $m || echo "STEP_FAILED format $m"; done; }
{ for s in ${STEPS:-speed faults chain clean format}; do $s; done; echo "NIGHT_DONE $(date -u +%T)"; } 2>&1 | grep --line-buffered -vE "Loading|deprec|forward_call|Token indices" | tee results/logs/night_$(date -u +%Y%m%d_%H%M).txt
