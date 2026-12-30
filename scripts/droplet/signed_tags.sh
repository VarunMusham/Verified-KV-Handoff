#!/bin/bash
# Every run reported in the paper, with the signed tag vectors. One job at a time.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs
Q=Qwen/Qwen2.5-7B M=mistralai/Mistral-7B-v0.1 F=tiiuae/Falcon3-7B-Base B=Qwen/Qwen2.5-14B
run() { echo "== $(date -u +%T) $*"; timeout -k 10 1500 python -u "$@" 2>&1 | grep -v -i -E "warning|deprecated|return forward"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
cov() { run experiments/coverage/coverage.py --limits 8 12 --model "$@"; }
spd() { run experiments/overhead/overhead.py --compile --reps 20 --model "$@"; }
{
  echo "commit $(cat COMMIT)"
  KVH_TEST_DEVICE=cuda run -m pytest -q
  for m in $Q $M $F $B; do cov $m --seqs 30 --trials 5000 --batch 64; cov $m --seqs 30 --trials 5000 --batch 64 --stage receive; done
  for m in $Q $M $F; do run experiments/coverage/clean_scores.py --model $m; done; run experiments/coverage/clean_scores.py --model $B --batch 16
  for f in MXFP6 MXFP4; do cov $Q --seqs 30 --trials 2000 --batch 64 --format $f; cov $Q --seqs 30 --trials 2000 --batch 64 --format $f --stage receive; done
  for s in 1 4; do cov $Q --seqs 30 --trials 5000 --batch 64 --stage compute --span $s; done
  cov $Q --seqs 16 --trials 2000 --batch 32 --prompt 2048
  spd $Q; spd $M --tokens 512 2048 4000; spd $F; spd $B --tokens 2048 8192
  for m in $Q $M $F; do spd $m --layerwise --tokens 2048; done
  for m in $Q $M $F $B; do run experiments/baselines/recompute_cost.py --model $m; done
  for m in $Q $M $F $B; do cov $m --seqs 30 --trials 15000 --batch 64 --stage compute --seed 1; done
  echo "ALL_RUNS_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/signed_$(date -u +%Y%m%d_%H%M).txt
