"""src/project/hashing.py — Calcul d'empreintes SHA-256 canoniques pour le dirty tracking."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.schemas.entity import EntitySchema
from src.schemas.project import GlobalStyleSchema
from src.schemas.scene import SceneStateSchema


def canonical_sha256(payload: dict[str, Any]) -> str:
    """Calcule un hash SHA-256 deterministe sur une serialisation JSON canonique."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    """Calcule le hash SHA-256 d'un fichier binaire par lecture par blocs."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def compute_style_hash(
    style: GlobalStyleSchema,
    project_dir: Path | None = None,
) -> str:
    """Calcule l'empreinte du style global en excluant style_hash et style_version."""
    payload = style.model_dump(mode="json", exclude={"style_hash", "style_version"})
    ref_hashes: dict[str, str] = {}

    if project_dir is not None:
        candidate_paths = list(style.style_ref_images)
        if style.lora_path:
            candidate_paths.append(style.lora_path)
        for rel_path in sorted(set(candidate_paths)):
            target = project_dir / rel_path
            if target.is_file():
                ref_hashes[rel_path] = file_sha256(target)

    payload["_ref_file_hashes"] = ref_hashes
    return canonical_sha256(payload)


def compute_entity_hash(entity: EntitySchema) -> str:
    """Calcule l'empreinte d'une entite en excluant son propre champ entity_hash."""
    payload = entity.model_dump(mode="json", exclude={"entity_hash"})
    return canonical_sha256(payload)


def compute_scene_hash(
    scene: SceneStateSchema,
    entity_hashes: dict[str, str] | None = None,
) -> str:
    """Calcule l'empreinte d'une scene en incluant les empreintes des entites referencees."""
    payload = scene.model_dump(mode="json", exclude={"scene_hash", "last_rendered_style_hash"})
    referenced_hashes: dict[str, str] = {}

    if entity_hashes:
        referenced_ids = sorted({inst.entity_id for inst in scene.entities})
        for entity_id in referenced_ids:
            if entity_id in entity_hashes:
                referenced_hashes[entity_id] = entity_hashes[entity_id]

    payload["_entity_hashes"] = referenced_hashes
    return canonical_sha256(payload)
