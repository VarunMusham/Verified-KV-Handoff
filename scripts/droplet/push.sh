#!/bin/bash
# Copy the committed code and the text corpus to a droplet. Run on the PC: push.sh root@<ip>
set -e; cd "$(git rev-parse --show-toplevel)"
[ -z "$(git status --porcelain)" ] || { echo "Commit first, so that results can be traced to a commit."; exit 1; }
o="-o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new"
git archive --format=tar.gz HEAD | ssh $o "$1" "mkdir -p /root/kvwitness && tar xz -C /root/kvwitness && echo $(git rev-parse HEAD) > /root/kvwitness/COMMIT"
scp -q $o data/corpus.txt "$1:/root/kvwitness/data/" 2>/dev/null || { ssh $o "$1" mkdir -p /root/kvwitness/data; scp -q $o data/corpus.txt "$1:/root/kvwitness/data/"; }
echo "pushed $(git rev-parse --short HEAD)"
