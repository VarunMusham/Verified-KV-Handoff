#!/bin/bash
# Rebuild data/corpus.txt, the evaluation text. It comes from third-party papers, so it is not stored in Git.
# Needs curl and pdftotext. Different pdftotext versions can give slightly different text.
set -e; cd "$(dirname "$0")/.."; mkdir -p data; t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
for id in 2610.18557 2608.01250 2612.32523 2604.17249 2610.02240; do
  curl -sfL -o "$t/$id.pdf" "https://arxiv.org/pdf/$id"; pdftotext "$t/$id.pdf" "$t/$id.txt"; cat "$t/$id.txt"
done > data/corpus.txt
wc -c data/corpus.txt
