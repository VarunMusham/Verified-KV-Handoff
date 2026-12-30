#!/bin/bash
# Prefill baseline in AMD's vLLM image. Usage: vllm.sh   (after push.sh; needs the models already downloaded)
cd /root/kvwitness; mkdir -p results/logs
run() { echo "== $(date -u +%T) $*"; timeout -k 10 600 docker run --rm --device /dev/kfd --device /dev/dri --ipc=host --security-opt seccomp=unconfined \
  -e HF_HUB_OFFLINE=1 -v /root/.cache/huggingface:/root/.cache/huggingface -v /root/kvwitness:/work -w /work --entrypoint python3 rocm/vllm:latest \
  experiments/overhead/vllm_prefill.py --model "$@" 2>&1 | grep -E '^\{|Error|error:' ; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"; docker image inspect rocm/vllm:latest --format '{{index .RepoDigests 0}}'
  run Qwen/Qwen2.5-7B
  run mistralai/Mistral-7B-v0.1 --tokens 512 2048 4000
  run tiiuae/Falcon3-7B-Base
  run Qwen/Qwen2.5-14B --tokens 2048 8192
  echo "VLLM_DONE $(date -u +%T)"
} 2>&1 | tee results/logs/vllm_$(date -u +%Y%m%d_%H%M).txt
