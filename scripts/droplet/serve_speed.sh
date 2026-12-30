#!/bin/bash
# Cost of the checks inside vLLM, on an otherwise idle GPU. Usage: serve_speed.sh <model> <tokens> [requests]   Results: results/vllm
# One server takes the modes in turn, one per request, so that drift hits all of them. DIR is the repository.
M=$1; T=$2; N=${3:-160}; export DIR=${DIR:-/root/kvwitness}; cd $DIR; mkdir -p results/vllm; o=results/vllm/${M##*/}_t$T; st=/dev/shm/speed_$$; rm -rf $st
run() { bash scripts/droplet/vllm_run.sh 900 experiments/vllm/serve.py "$@" > /tmp/serve_$$.out 2>&1; grep -E "SERVE_DONE" /tmp/serve_$$.out || { echo "STEP_FAILED $*"; grep -E "Error" /tmp/serve_$$.out | tail -2 | cut -c1-200; }; }
A="--model $M --tokens $T --requests $N --memory ${MEM:-0.3} --store $st"
run prefill --plain $A --out ${o}_plain.json; run prefill --mode cycle $A --out ${o}_prefill.json; run decode --mode cycle $A --out ${o}_decode.json
rm -rf $st; run prefill --mode cycle --timing $A --requests 40 --out ${o}_prefill_steps.json; run decode --mode cycle --timing $A --requests 40 --out ${o}_decode_steps.json; rm -rf $st; echo SPEED_DONE
