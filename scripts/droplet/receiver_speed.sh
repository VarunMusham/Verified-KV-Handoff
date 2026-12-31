#!/bin/bash
# Cost inside vLLM when only the receiver checks. Usage: receiver_speed.sh <model> <tokens> [requests]   Results: results/vllm_receiver
# As serve_speed.sh, but the fourth mode is "receiver" instead of "layers".
M=$1; T=$2; N=${3:-160}; export DIR=${DIR:-/root/kvwitness} KVW_FOURTH=receiver; cd $DIR; mkdir -p results/vllm_receiver; o=results/vllm_receiver/${M##*/}_t$T; st=/dev/shm/speed_$$; rm -rf $st
run() { bash scripts/droplet/vllm_run.sh 900 experiments/vllm/serve.py "$@" > /tmp/serve_$$.out 2>&1; grep -E "SERVE_DONE" /tmp/serve_$$.out || { echo "STEP_FAILED $*"; grep -E "Error" /tmp/serve_$$.out | tail -2 | cut -c1-300; }; }
A="--model $M --tokens $T --requests $N --memory ${MEM:-0.3} --store $st"
run prefill --plain $A --out ${o}_plain.json; run prefill --mode cycle $A --out ${o}_prefill.json; run decode --mode cycle $A --out ${o}_decode.json; rm -rf $st; echo SPEED_DONE
