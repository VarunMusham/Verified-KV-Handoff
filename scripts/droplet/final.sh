#!/bin/bash
# Every run reported in the paper, on one code version. One job at a time: a single job already fills the GPU.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs; log=results/logs/final_$(date -u +%Y%m%d_%H%M).txt
Q=Qwen/Qwen2.5-7B M=mistralai/Mistral-7B-v0.1 F=tiiuae/Falcon3-7B-Base B=Qwen/Qwen2.5-14B
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1500 python "$@" 2>&1 | grep -v -i -E "warning|return forward_call|deprecated"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
cov() { run experiments/coverage/coverage.py --batch 64 --model "$@"; }
spd() { run experiments/overhead/overhead.py --compile --reps 20 --model "$@"; }
{
  echo "commit $(cat COMMIT)"; python -m pip list 2>/dev/null | grep -E "^(torch|transformers|triton) "
  KVH_TEST_DEVICE=cuda run -m pytest -q
  for m in $Q $M $F; do cov $m --trials 5000 --seqs 30; done
  spd $Q; spd $M --tokens 512 2048 4000; spd $F                             # Mistral's window is 4,096 tokens
  for m in $Q $M $F; do spd $m --layerwise --tokens 2048; spd $m --batch 8 --tokens 2048; done
  cov $Q --trials 2000 --seqs 30 --format MXFP6
  cov $Q --trials 2000 --seqs 30 --format MXFP4
  cov $Q --trials 2000 --prompt 2048 --batch 32
  cov $B --trials 2000 --batch 32
  spd $B --tokens 2048 8192
  echo "FINAL_DONE $(date -u +%T)"
} 2>&1 | tee "$log"
