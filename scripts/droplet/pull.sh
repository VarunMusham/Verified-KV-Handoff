#!/bin/bash
# Copy results back from a droplet, without the large capture files. Run on the PC: pull.sh root@<ip>
set -e; cd "$(git rev-parse --show-toplevel)"
ssh -o BatchMode=yes -o ConnectTimeout=15 "$1" "cd /root/kvhandoff && tar cz --exclude=capture.pt results" | tar xz
git status --short results
