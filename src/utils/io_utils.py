"""src/utils/io_utils.py — Entrees/sorties atomiques JSON/YAML et gestion des runs."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunPaths:
    """Arborescence horodatee d'une execution dans runs/."""

    base_dir: Path
    passes_dir: Path
    outputs_dir: Path
    logs_dir: Path


def ensure_dir(path: Path) -> Path:
    """Cree le dossier cible et ses parents si necessaire."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _atomic_write_text(path: Path, content: str) -> None:
    ensure_dir(path.parent)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=path.suffix, dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def read_json(path: Path) -> dict[str, Any]:
    """Lit un fichier JSON et garantit un dictionnaire en sortie."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Le fichier JSON '{path}' doit contenir un objet JSON.")
    return data


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Ecrit un dictionnaire en JSON formate de maniere atomique."""
    content = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(path, content)


def read_yaml(path: Path) -> dict[str, Any]:
    """Lit un fichier YAML et garantit un dictionnaire en sortie."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Le fichier YAML '{path}' doit contenir un mapping.")
    return data


def write_yaml_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Ecrit un dictionnaire en YAML de maniere atomique."""
    content = yaml.safe_dump(payload, sort_keys=False, allow_unicode=False)
    _atomic_write_text(path, content)


def setup_run_paths(runs_dir: Path, project_id: str, workflow: str) -> RunPaths:
    """Cree un dossier d'execution horodate sous runs/<project>/<workflow>/<timestamp>."""
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    base_dir = runs_dir / project_id.strip().lower() / workflow.strip().lower() / timestamp
    passes_dir = ensure_dir(base_dir / "passes")
    outputs_dir = ensure_dir(base_dir / "outputs")
    logs_dir = ensure_dir(base_dir / "logs")
    return RunPaths(
        base_dir=base_dir,
        passes_dir=passes_dir,
        outputs_dir=outputs_dir,
        logs_dir=logs_dir,
    )
