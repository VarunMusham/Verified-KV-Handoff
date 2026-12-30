#!/bin/bash
# Speed cost and fault coverage for each model given. Run on the droplet: session.sh <hf-model> [more models]
# Jobs run one at a time, because timing needs the GPU to itself and parallel model copies stalled it before.
. /root/kvwitness/scripts/droplet/env.sh
mkdir -p results/logs; log=results/logs/session_$(date -u +%Y%m%d_%H%M).log
step() { echo "== $(date -u +%T) $*"; timeout -k 10 ${STEP_LIMIT:-900} "$@" 2>&1 | grep -v -i -E "warning|return forward_call"; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"; amd-smi static --asic | grep -E "MARKET_NAME|VBIOS" ; python -m pip list 2>/dev/null | grep -E "^(torch|transformers) "
  KVH_TEST_DEVICE=cuda step python -m pytest -q
  for m in "$@"; do
    step python experiments/overhead/overhead.py --model $m --compile
    step python experiments/overhead/overhead.py --model $m --compile --layerwise --tokens 2048
    step python experiments/overhead/overhead.py --model $m --compile --batch 8 --tokens 2048
  done
  for m in "$@"; do step python experiments/coverage/coverage.py --model $m --prompt ${PROMPT:-1024} --trials ${TRIALS:-1000} --batch ${BATCH:-32}; done
  echo "SESSION_DONE $(date -u +%T)"
} 2>&1 | tee "$log"
