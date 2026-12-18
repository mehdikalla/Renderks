#!/bin/bash
# Fichier : scripts/run.sh

set -euo pipefail

GPU_ID=""
ARGS=()

# Extraction du GPU et conversion des raccourcis de mode pour main.py
while [[ "$#" -gt 0 ]]; do
    case "$1" in
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --init)
            ARGS+=("--mode" "init")
            shift
            ;;
        --concept)
            ARGS+=("--mode" "concept")
            shift
            ;;
        --pose)
            ARGS+=("--mode" "pose")
            shift
            ;;
        --render)
            ARGS+=("--mode" "render")
            shift
            ;;
        --batch)
            ARGS+=("--mode" "batch")
            shift
            ;;
        --ui)
            ARGS+=("--mode" "ui")
            shift
            ;;
        *)
            ARGS+=("$1")
            shift
            ;;
    esac
done

if [ -n "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "[INFO] Execution verrouillee sur le GPU : $GPU_ID"
fi

python3 main.py "${ARGS[@]}"
