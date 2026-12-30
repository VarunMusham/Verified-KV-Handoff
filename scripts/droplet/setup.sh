#!/bin/bash
# Prepare a fresh MI300X droplet. Run on the droplet: setup.sh <hf-model> [more models]
set -e
mkdir -p /root/kvwitness; cd /root; export HF_HUB_DISABLE_TELEMETRY=1
[ -x venv/bin/pip ] || python3 -m venv venv || { apt-get update -qq; apt-get install -y -qq python3-venv; python3 -m venv venv; }
(apt-get install -y -qq python3-dev gcc g++ || { apt-get update -qq; apt-get install -y -qq python3-dev gcc g++; }) >/dev/null   # torch.compile needs these
venv/bin/pip install -q huggingface_hub
(for m in "$@"; do venv/bin/hf download "$m" --exclude "*.bin" >/dev/null; done) & dl=$!
venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/rocm10.2
venv/bin/pip install -q transformers safetensors numpy accelerate pytest
wait $dl
venv/bin/python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))"
echo SETUP_DONE
