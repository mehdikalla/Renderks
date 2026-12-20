#!/usr/bin/env bash
# scripts/run_vastai_studio.sh — Lanceur production Renderks Studio sur Vast.ai / GPU Linux
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

echo "[INFO] Verification GPU CUDA..."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
    echo "[AVERTISSEMENT] nvidia-smi introuvable : execution sur CPU si CUDA indisponible."
fi

if [[ -n "${RENDERKS_MODEL_PATH:-}" ]]; then
    echo "[INFO] Checkpoint SDXL personnalise detecte : ${RENDERKS_MODEL_PATH}"
    python3 - "${RENDERKS_MODEL_PATH}" <<'PY'
import sys
from pathlib import Path
import yaml

model_path = sys.argv[1]
cfg_path = Path("config.yaml")
data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
if not isinstance(data, dict):
    data = {}
data["base_model_id"] = model_path
data["ai_backend"] = "diffusers_sdxl"
data["fast_dev_run"] = False
cfg_path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
print(f"[INFO] config.yaml mis a jour avec base_model_id={model_path}")
PY
fi

if [[ ! -f "frontend/dist/index.html" ]]; then
    if command -v npm >/dev/null 2>&1 && [[ -f "frontend/package.json" ]]; then
        echo "[INFO] Build frontend React/Vite manquant, compilation en cours..."
        npm --prefix frontend install --no-audit --no-fund
        npm --prefix frontend run build
    else
        echo "[AVERTISSEMENT] frontend/dist/index.html absent et npm indisponible."
    fi
fi

UI_PORT="${RENDERKS_UI_PORT:-8080}"
echo "[INFO] Demarrage Renderks Studio Web sur 0.0.0.0:${UI_PORT}"
echo "[INFO] Tunnel SSH recommande : ssh -p <PORT_SSH> -L ${UI_PORT}:localhost:${UI_PORT} root@<IP_VASTAI>"

PYTHON_BIN="python3"
if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
fi

exec "${PYTHON_BIN}" main.py --mode ui --ui_engine web --ui_host 0.0.0.0 --ui_port "${UI_PORT}"
