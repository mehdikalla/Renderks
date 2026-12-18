"""src/project/registry.py — Registre local des entites d'un projet Renderks."""

from __future__ import annotations

import shutil
from pathlib import Path

from src.project.hashing import compute_entity_hash
from src.project.manager import ProjectManager
from src.schemas.entity import EntityCategory, EntitySchema, EntityStatus
from src.schemas.project import validate_slug
from src.utils.io_utils import ensure_dir, read_json, write_json_atomic


class EntityRegistry:
    """Gere le cycle de vie des entites (draft -> validated) au sein d'un projet."""

    ENTITY_FILENAME = "entity.json"

    def __init__(self, project_manager: ProjectManager, project_id: str) -> None:
        self.project_manager = project_manager
        self.project_id = validate_slug(project_id, "project_id")

    def get_entity_dir(self, entity_id: str) -> Path:
        """Retourne le dossier disque d'une entite."""
        validate_slug(entity_id, "entity_id")
        return self.project_manager.get_project_dir(self.project_id) / "entities" / entity_id

    def create_draft(self, entity: EntitySchema) -> EntitySchema:
        """Enregistre une nouvelle entite en brouillon et met a jour project.yaml."""
        entity_dir = self.get_entity_dir(entity.entity_id)
        entity_file = entity_dir / self.ENTITY_FILENAME
        if entity_file.exists():
            raise FileExistsError(
                f"L'entite '{entity.entity_id}' existe deja dans le projet '{self.project_id}'."
            )

        for subdir in ("concept_panel", "canonical_refs", "rig"):
            ensure_dir(entity_dir / subdir)

        draft = entity.model_copy(update={"status": "draft"})
        draft = draft.model_copy(update={"entity_hash": compute_entity_hash(draft)})
        write_json_atomic(entity_file, draft.model_dump(mode="json"))

        project = self.project_manager.load_project(self.project_id)
        if draft.entity_id not in project.entity_ids:
            updated_ids = [*project.entity_ids, draft.entity_id]
            self.project_manager.save_project(
                project.model_copy(update={"entity_ids": updated_ids})
            )

        return draft

    def save_entity(self, entity: EntitySchema) -> EntitySchema:
        """Met a jour une entite existante en recalculant son entity_hash."""
        entity_dir = self.get_entity_dir(entity.entity_id)
        ensure_dir(entity_dir)
        updated = entity.model_copy(update={"entity_hash": compute_entity_hash(entity)})
        write_json_atomic(entity_dir / self.ENTITY_FILENAME, updated.model_dump(mode="json"))
        return updated

    def validate_entity(
        self,
        entity_id: str,
        primary_image: str,
        face_crop_image: str | None = None,
        selected_variation_id: str | None = None,
    ) -> EntitySchema:
        """Fait passer une entite du statut draft a validated avec ses references 2D."""
        entity = self.get_entity(entity_id)
        new_refs = entity.canonical_refs.model_copy(
            update={
                "primary_image": primary_image,
                "face_crop_image": face_crop_image,
            }
        )
        new_concept = entity.concept.model_copy(
            update={"selected_variation_id": selected_variation_id}
        )
        validated = entity.model_copy(
            update={
                "status": "validated",
                "canonical_refs": new_refs,
                "concept": new_concept,
            }
        )
        return self.save_entity(validated)

    def get_entity(self, entity_id: str) -> EntitySchema:
        """Charge et valide entity.json pour l'identifiant donne."""
        entity_file = self.get_entity_dir(entity_id) / self.ENTITY_FILENAME
        if not entity_file.is_file():
            raise FileNotFoundError(
                f"Entite '{entity_id}' introuvable dans le projet '{self.project_id}'."
            )
        return EntitySchema.model_validate(read_json(entity_file))

    def list_entities(
        self,
        category: EntityCategory | None = None,
        status: EntityStatus | None = None,
    ) -> list[EntitySchema]:
        """Liste les entites du projet avec filtrage optionnel par categorie et statut."""
        entities_root = self.project_manager.get_project_dir(self.project_id) / "entities"
        if not entities_root.is_dir():
            return []

        results: list[EntitySchema] = []
        for entry in sorted(entities_root.iterdir()):
            entity_file = entry / self.ENTITY_FILENAME
            if not entity_file.is_file():
                continue
            entity = EntitySchema.model_validate(read_json(entity_file))
            if category is not None and entity.category != category:
                continue
            if status is not None and entity.status != status:
                continue
            results.append(entity)
        return results

    def get_entity_hashes(self) -> dict[str, str]:
        """Retourne le dictionnaire {entity_id: entity_hash} de toutes les entites."""
        return {entity.entity_id: entity.entity_hash for entity in self.list_entities()}

    def delete_entity(self, entity_id: str) -> None:
        """Supprime une entite du disque et la retire de project.yaml."""
        entity_dir = self.get_entity_dir(entity_id)
        if not (entity_dir / self.ENTITY_FILENAME).is_file():
            raise FileNotFoundError(
                f"Entite '{entity_id}' introuvable dans le projet '{self.project_id}'."
            )

        shutil.rmtree(entity_dir)
        project = self.project_manager.load_project(self.project_id)
        if entity_id in project.entity_ids:
            updated_ids = [eid for eid in project.entity_ids if eid != entity_id]
            self.project_manager.save_project(
                project.model_copy(update={"entity_ids": updated_ids})
            )
