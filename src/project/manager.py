"""src/project/manager.py — Gestion du cycle de vie d'un projet Renderks sur disque."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from src.project.hashing import compute_style_hash
from src.schemas.project import GlobalStyleSchema, ProjectSchema, RenpyTargetConfig, validate_slug
from src.utils.io_utils import ensure_dir, read_yaml, write_yaml_atomic


class ProjectManager:
    """Gere la creation, le chargement, la sauvegarde et le style global des projets."""

    PROJECT_FILENAME = "project.yaml"

    def __init__(self, projects_dir: Path | str) -> None:
        self.projects_dir = Path(projects_dir)

    def get_project_dir(self, project_id: str) -> Path:
        """Retourne le dossier racine d'un projet valide."""
        validate_slug(project_id, "project_id")
        return self.projects_dir / project_id

    def project_exists(self, project_id: str) -> bool:
        """Indique si le fichier project.yaml existe pour ce project_id."""
        return (self.get_project_dir(project_id) / self.PROJECT_FILENAME).is_file()

    def list_projects(self) -> list[str]:
        """Liste les identifiants des projets valides presents dans projects_dir."""
        if not self.projects_dir.is_dir():
            return []
        result: list[str] = []
        for entry in sorted(self.projects_dir.iterdir()):
            if entry.is_dir() and (entry / self.PROJECT_FILENAME).is_file():
                result.append(entry.name)
        return result

    def init_project(
        self,
        project_id: str,
        name: str,
        global_style: GlobalStyleSchema | None = None,
        renpy_target: RenpyTargetConfig | None = None,
        overwrite: bool = False,
    ) -> ProjectSchema:
        """Initialise l'arborescence disque d'un nouveau projet et ecrit project.yaml."""
        project_dir = self.get_project_dir(project_id)
        project_file = project_dir / self.PROJECT_FILENAME

        if project_file.exists() and not overwrite:
            raise FileExistsError(
                f"Le projet '{project_id}' existe deja dans '{project_dir}'. "
                "Utilisez overwrite=True pour reinitialiser."
            )

        for subdir in ("style_refs", "entities", "scenes", "exports/renpy"):
            ensure_dir(project_dir / subdir)

        style = (global_style or GlobalStyleSchema()).model_copy()
        style_hash = compute_style_hash(style, project_dir=project_dir)
        style = style.model_copy(update={"style_hash": style_hash, "style_version": 1})

        project = ProjectSchema(
            project_id=project_id,
            name=name,
            renpy_target=renpy_target or RenpyTargetConfig(),
            global_style=style,
            entity_ids=[],
        )
        write_yaml_atomic(project_file, project.model_dump(mode="json"))
        return project

    def load_project(self, project_id: str) -> ProjectSchema:
        """Charge et valide project.yaml pour le projet demande."""
        project_file = self.get_project_dir(project_id) / self.PROJECT_FILENAME
        if not project_file.is_file():
            raise FileNotFoundError(f"Projet '{project_id}' introuvable : '{project_file}'.")
        raw = read_yaml(project_file)
        return ProjectSchema.model_validate(raw)

    def save_project(self, project: ProjectSchema) -> ProjectSchema:
        """Sauvegarde le projet et incremente style_version si le hash de style a change."""
        project_dir = self.get_project_dir(project.project_id)
        ensure_dir(project_dir)

        prev_hash = project.global_style.style_hash
        new_hash = compute_style_hash(project.global_style, project_dir=project_dir)
        new_version = project.global_style.style_version
        if prev_hash and new_hash != prev_hash:
            new_version += 1

        updated_style = project.global_style.model_copy(
            update={"style_hash": new_hash, "style_version": new_version}
        )
        updated_project = project.model_copy(update={"global_style": updated_style})
        write_yaml_atomic(
            project_dir / self.PROJECT_FILENAME,
            updated_project.model_dump(mode="json"),
        )
        return updated_project

    def update_style(self, project_id: str, **updates: Any) -> ProjectSchema:
        """Met a jour le style global d'un projet et recalcule son empreinte."""
        project = self.load_project(project_id)
        new_style = project.global_style.model_copy(update=updates)
        updated_project = project.model_copy(update={"global_style": new_style})
        return self.save_project(updated_project)

    def delete_project(self, project_id: str) -> None:
        """Supprime definitivement le dossier d'un projet existant."""
        if not self.project_exists(project_id):
            raise FileNotFoundError(f"Projet '{project_id}' introuvable.")
        shutil.rmtree(self.get_project_dir(project_id))
