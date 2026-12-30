#!/bin/bash
# Detection runs in parallel, output damage one format at a time. Usage: droplet_gate.sh <hf-model>
cd /root/ocp; export USE_HUB_KERNELS=0 MODEL=$1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 N_HARM=${N_HARM:-4000} BATCH=${BATCH:-62} OMP_NUM_THREADS=4
P="venv/bin/python 01_local_gate.py"; mkdir -p logs; T=$(date +%s)
(while true; do echo "$(date +%s) $(amd-smi metric --power --usage | grep -oP '(GFX_ACTIVITY|SOCKET_POWER): \K[0-9]+' | tr '\n' ' ')"; sleep 2; done) > logs/util.txt & U=$!
$P capture corpus.txt > logs/capture.log 2>&1 || { tail -5 logs/capture.log; kill $U; echo GATE_FAILED; exit 1; }
J=(); for f in BF16 MXFP8 MXFP6 MXFP4; do $P detect $f > logs/detect_$f.log 2>&1 & J+=($!); done; wait "${J[@]}"
# one at a time: four FP32 copies sharing the GPU stalled each other (30 Dec run)
for f in BF16 MXFP8 MXFP6 MXFP4; do $P harm $f > logs/harm_$f.log 2>&1; done
kill $U; tail -qn 1 logs/capture.log logs/detect_*.log logs/harm_*.log
awk '{g+=$2;p+=$3;n++} END{printf "mean GPU use %.0f%%, mean power %.0f W\n",g/n,p/n}' logs/util.txt
echo "GATE_DONE in $(( $(date +%s)-T )) s"
