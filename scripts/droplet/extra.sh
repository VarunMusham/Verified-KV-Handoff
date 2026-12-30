#!/bin/bash
# Second wave: other formats, longer prompts and a larger model. Waits for session.sh to finish first.
. /root/kvwitness/scripts/droplet/env.sh
while pgrep -f "^bash scripts/droplet/session.sh" >/dev/null; do sleep 2; done
log=results/logs/extra_$(date -u +%Y%m%d_%H%M).log
cov() { echo "== $(date -u +%T) coverage $*"; timeout -k 10 1200 python experiments/coverage/coverage.py "$@" 2>&1 | grep -v -i warning; [ "${PIPESTATUS[0]}" = 0 ] || echo "STEP_FAILED: $*"; }
{
  echo "commit $(cat COMMIT)"
  cov --model Qwen/Qwen2.5-7B
  cov --model Qwen/Qwen2.5-7B --format MXFP4
  cov --model Qwen/Qwen2.5-7B --format MXFP6
  cov --model Qwen/Qwen2.5-7B --prompt 2048 --batch 24
  cov --model Qwen/Qwen2.5-14B --trials 600 --batch 16
  python experiments/overhead/overhead.py --model Qwen/Qwen2.5-14B --compile 2>&1 | grep "^{"
  echo "EXTRA_DONE $(date -u +%T)"
} 2>&1 | tee "$log"
