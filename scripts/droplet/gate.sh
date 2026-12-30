#!/bin/bash
# Full gate experiment for one model. Run on the droplet: gate.sh <hf-model>
. /root/kvhandoff/scripts/droplet/env.sh
export MODEL=$1 N_HARM=${N_HARM:-4000} BATCH=${BATCH:-62}
cd experiments/gate; set -e
python gate.py capture ../../data/corpus.txt
pids=(); for f in BF16 MXFP8 MXFP6 MXFP4; do python gate.py detect $f & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
# One at a time: four FP32 model copies sharing the GPU stalled each other on 2026-12-30.
for f in BF16 MXFP8 MXFP6 MXFP4; do python gate.py harm $f; done
python range_baseline.py; python structured_faults.py
echo GATE_DONE
