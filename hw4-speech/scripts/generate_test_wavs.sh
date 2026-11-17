#!/bin/bash
set -euo pipefail

SCRATCH_DIR="${SCRATCH_DIR:-$HOME/scratch}"
IMAGE="${IMAGE:-$SCRATCH_DIR/agent.sif}"
HF_HOME="/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache"
OUTPUT_DIR="${1:-synthetic_recordings}"

module load apptainer 2>/dev/null || true

apptainer exec \
    --bind "$PWD:/work" \
    --bind "$HF_HOME:$HF_HOME:ro" \
    --env PYTHONPATH=/work \
    --env HF_HOME="$HF_HOME" \
    --env HF_HUB_OFFLINE=1 \
    --env PYTHONNOUSERSITE=1 \
    "$IMAGE" \
    python3 /work/scripts/generate_test_wavs.py \
    --output-directory "/work/$OUTPUT_DIR"
