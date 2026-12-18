"""src/project/scene_store.py — Persistance des scenes JSON et detection de scenes obsoletes."""

from __future__ import annotations

from pathlib import Path

from src.project.hashing import compute_scene_hash
from src.project.manager import ProjectManager
from src.schemas.project import validate_slug
from src.schemas.scene import SceneStateSchema
from src.utils.io_utils import ensure_dir, read_json, write_json_atomic


class SceneStore:
    """Gere la lecture/ecriture des scenes legeres et le suivi de re-rendu batch."""

    def __init__(self, project_manager: ProjectManager, project_id: str) -> None:
        self.project_manager = project_manager
        self.project_id = validate_slug(project_id, "project_id")

    def get_scenes_dir(self) -> Path:
        """Retourne le dossier contenant les fichiers JSON de scene."""
        return self.project_manager.get_project_dir(self.project_id) / "scenes"

    def get_scene_path(self, scene_id: str) -> Path:
        """Retourne le chemin vers le fichier JSON d'une scene."""
        validate_slug(scene_id, "scene_id")
        return self.get_scenes_dir() / f"{scene_id}.json"

    def save_scene(
        self,
        scene: SceneStateSchema,
        entity_hashes: dict[str, str] | None = None,
    ) -> SceneStateSchema:
        """Enregistre une scene de maniere atomique apres recalcul de scene_hash."""
        if scene.project_id != self.project_id:
            raise ValueError(
                f"La scene '{scene.scene_id}' appartient au projet '{scene.project_id}', "
                f"pas a '{self.project_id}'."
            )
        ensure_dir(self.get_scenes_dir())
        new_hash = compute_scene_hash(scene, entity_hashes=entity_hashes)
        updated = scene.model_copy(update={"scene_hash": new_hash})
        write_json_atomic(self.get_scene_path(scene.scene_id), updated.model_dump(mode="json"))
        return updated

    def load_scene(self, scene_id: str) -> SceneStateSchema:
        """Charge et valide le fichier JSON d'une scene."""
        scene_path = self.get_scene_path(scene_id)
        if not scene_path.is_file():
            raise FileNotFoundError(
                f"Scene '{scene_id}' introuvable dans le projet '{self.project_id}'."
            )
        return SceneStateSchema.model_validate(read_json(scene_path))

    def list_scenes(self) -> list[SceneStateSchema]:
        """Retourne la liste triee des scenes du projet."""
        scenes_dir = self.get_scenes_dir()
        if not scenes_dir.is_dir():
            return []
        scenes: list[SceneStateSchema] = []
        for path in sorted(scenes_dir.glob("*.json")):
            scenes.append(SceneStateSchema.model_validate(read_json(path)))
        return scenes

    def mark_rendered(
        self,
        scene_id: str,
        style_hash: str,
        entity_hashes: dict[str, str] | None = None,
    ) -> SceneStateSchema:
        """Met a jour last_rendered_style_hash et scene_hash apres un rendu reussi."""
        scene = self.load_scene(scene_id)
        updated = scene.model_copy(update={"last_rendered_style_hash": style_hash})
        return self.save_scene(updated, entity_hashes=entity_hashes)

    def find_dirty_scenes(
        self,
        current_style_hash: str,
        current_entity_hashes: dict[str, str] | None = None,
    ) -> list[SceneStateSchema]:
        """Retourne les scenes devant etre re-rendues suite a un changement de style ou de scene."""
        dirty: list[SceneStateSchema] = []
        for scene in self.list_scenes():
            expected_hash = compute_scene_hash(scene, entity_hashes=current_entity_hashes)
            style_changed = scene.last_rendered_style_hash != current_style_hash
            geometry_or_entity_changed = scene.scene_hash != expected_hash
            if style_changed or geometry_or_entity_changed:
                dirty.append(scene)
        return dirty

    def delete_scene(self, scene_id: str) -> None:
        """Supprime le fichier JSON d'une scene existante."""
        scene_path = self.get_scene_path(scene_id)
        if not scene_path.is_file():
            raise FileNotFoundError(
                f"Scene '{scene_id}' introuvable dans le projet '{self.project_id}'."
            )
        scene_path.unlink()
