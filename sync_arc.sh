#!/bin/bash
set -euo pipefail

REMOTE_ROOT="${1:-arc:/data/engs-pnpl/glandau/MEG2SEM/DAscolli}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

rsync -avz \
  "$SCRIPT_DIR/decode_pj.sbatch" \
  "$REMOTE_ROOT/"

rsync -avz \
  "$SCRIPT_DIR/sentence_decoding/main.py" \
  "$REMOTE_ROOT/sentence_decoding/"

rsync -avz \
  "$SCRIPT_DIR/sentence_decoding/pl_module.py" \
  "$REMOTE_ROOT/sentence_decoding/"

rsync -avz \
  "$SCRIPT_DIR/sentence_decoding/grids/test_pj.py" \
  "$REMOTE_ROOT/sentence_decoding/grids/"
