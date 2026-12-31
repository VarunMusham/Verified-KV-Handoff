#!/bin/bash
# Faults inside a running vLLM pair: 200 requests per case, one fault each; ulp is a control, one rounding step in one value; table is a lasting defect in the position table of the sender. Usage: [CASES=...] [MODES=...] serve_faults.sh <model>
M=$1; export DIR=${DIR:-/root/kvwitness}; cd $DIR; mkdir -p results/vllm; export KVW_FOURTH=receiver; st=/dev/shm/faults_$$
run() { bash scripts/droplet/vllm_run.sh 900 experiments/vllm/serve.py "$@" > /tmp/faults_$$.out 2>&1; grep -E "SERVE_DONE" /tmp/faults_$$.out || { echo "STEP_FAILED $*"; grep -E "Error" /tmp/faults_$$.out | tail -2 | cut -c1-200; }; }
A="--model $M --tokens 1024 --requests 200 --memory ${MEM:-0.3} --generate 32 --cache-gb ${CACHE_GB:-0}"; o=results/vllm/${M##*/}_faults
CASES=${CASES:-clean project ulp encode decode}
MODES=${MODES:-none kvwitness}
[[ $CASES == *clean* && $MODES == *none* ]] && run decode --plain $A --store $st --out ${o}_plain.json      # the text without any handoff: what a repeated prefill must give
for m in $MODES; do for f in $CASES; do
  rm -rf $st; p=""; d=""; [[ $f =~ ^(project|ulp|encode|table)$ ]] && p="--fault $f"; [ $f = decode ] && d="--fault decode"
  run prefill --mode $m $A --store $st $p --out ${o}_${m}_${f}_prefill.json; RUNNER=$DECODE_RUNNER run decode --mode $m $A --store $st $d --out ${o}_${m}_${f}_decode.json; done; done; rm -rf $st; echo FAULTS_DONE
