#!/bin/bash
# Projection faults that spread through later layers, with no-fault controls, on all four models.
. /root/kvwitness/scripts/droplet/env.sh; cd /root/kvwitness
{ for m in "Qwen/Qwen2.5-7B --groups 500" "mistralai/Mistral-7B-v0.1 --groups 500" "tiiuae/Falcon3-7B-Base --groups 500" "Qwen/Qwen2.5-14B --groups 250 --seqs 25"; do echo "== $(date -u +%T) $m"; python -u experiments/spread/spread.py --model $m || echo SPREAD_FAILED; done; echo ALL_SPREAD_DONE; } 2>&1 | grep --line-buffered -vE "Loading|deprec|forward_call" | tee results/logs/spread_$(date -u +%Y%m%d_%H%M).txt
