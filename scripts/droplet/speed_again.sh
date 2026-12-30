#!/bin/bash
# Speed inside vLLM on all models, once the night queue has left the GPU idle. Usage: speed_again.sh   Prints SPEED_AGAIN_DONE
cd /root/kvwitness; until grep -q NIGHT_DONE /root/night.out; do sleep 20; done
for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B mistralai/Mistral-7B-v0.1 tiiuae/Falcon3-7B-Base Qwen/Qwen2.5-14B; do echo "== $(date -u +%T) speed $m"; bash scripts/droplet/serve_speed.sh $m 2048; done
for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do for t in 512 8192; do echo "== $(date -u +%T) speed $m $t"; bash scripts/droplet/serve_speed.sh $m $t 80; done; done; echo "SPEED_AGAIN_DONE $(date -u +%T)"
