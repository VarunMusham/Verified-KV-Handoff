#!/bin/bash
# Faults inside vLLM when only the receiver checks, and wrong position tables in every mode, on two models. Nothing is timed, so four runs share the GPU.
# In this vLLM build (0.32.1.dev0+g5df63a720) the new model runner crashes when a request is computed again after a failed load, with any connector
# that reports the failure: the scheduler rewinds the count of computed tokens on the CPU, not the copy on the GPU. The decode server uses the older runner.
export DIR=${DIR:-/root/kvwitness} MEM=0.22 CACHE_GB=6 DECODE_RUNNER=0; cd $DIR
lane() { M=$1 MODES="$2" CASES="$3"; export MODES CASES; bash scripts/droplet/serve_faults.sh $M; }
for m in Qwen/Qwen2.5-7B Qwen/Qwen3-8B; do
  ( lane $m receiver "clean project ulp"; lane $m none table ) &
  ( lane $m receiver "encode decode table"; lane $m kvwitness table ) &
done; wait; echo "RECEIVER_FAULTS_DONE $(date -u +%T)"
