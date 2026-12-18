#!/bin/bash
# Fichier : scripts/setup_vastai.sh
# Initialise une instance PyTorch Vast.ai sans ecraser l'installation CUDA existante.

set -euo pipefail

echo "[INFO] Verification de l'environnement Python et CUDA..."
python3 --version
python3 - <<'PY'
try:
    import torch
    print(f"[INFO] PyTorch detecte : {torch.__version__} | CUDA disponible : {torch.cuda.is_available()}")
except ImportError:
    print("[AVERTISSEMENT] PyTorch absent de cet environnement.")
PY

echo "[INFO] Installation des dependances coeur (CPU/3D/UI)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[INFO] Installation des dependances IA (sans modifier torch)..."
pip install --no-deps -r requirements-ai.txt || pip install -r requirements-ai.txt

echo "[INFO] Verification rapide des imports critiques..."
python3 - <<'PY'
import pydantic, yaml, numpy, scipy, trimesh, moderngl, PIL, cv2, jinja2, httpx, fastapi, uvicorn, viser
print("[INFO] Imports coeur OK.")
PY

if command -v npm >/dev/null 2>&1 && [ -f "frontend/package.json" ]; then
    echo "[INFO] Compilation du frontend Renderks Studio..."
    npm --prefix frontend install
    npm --prefix frontend run build
fi

if command -v pytest >/dev/null 2>&1 && [ -d "tests" ]; then
    echo "[INFO] Lancement de la suite de tests..."
    pytest
fi
