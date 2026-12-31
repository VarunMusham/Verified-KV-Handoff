#!/bin/bash
# Run a script inside the vLLM image: vllm_run.sh <seconds> script args...; DIR is the repository
n=kvw_$$; t=$1; shift; trap "docker rm -f $n >/dev/null 2>&1" EXIT
timeout $t docker run --rm --name $n --device /dev/kfd --device /dev/dri --ipc=host --security-opt seccomp=unconfined -e HF_HUB_OFFLINE=1 -e KVW_FOURTH=${KVW_FOURTH:-layers} ${RUNNER:+-e VLLM_USE_V2_MODEL_RUNNER=$RUNNER} -v /root/.cache/huggingface:/root/.cache/huggingface -v ${DIR:-/root/dev}:/work -w /work --entrypoint python3 rocm/vllm:latest "$@"
