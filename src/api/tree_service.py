"""src/api/tree_service.py — Arborescence fichiers projet et resolution securisee."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from src.api.schemas import FileNodeKind, FileTreeNode
from src.project import EntityRegistry, ProjectManager, SceneStore
from src.schemas import EntitySchema, SceneStateSchema


def _guess_mime(path: Path) -> str:
    if path.suffix.lower() == ".webp":
        return "image/webp"
    if path.suffix.lower() == ".rpy":
        return "text/plain; charset=utf-8"
    if path.suffix.lower() in (".yaml", ".yml"):
        return "text/yaml; charset=utf-8"
    if path.suffix.lower() == ".json":
        return "application/json"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def resolve_safe_project_file(
    manager: ProjectManager,
    project_id: str,
    rel_path: str,
) -> Path:
    """Resout un chemin relatif au sein du projet en bloquant tout path traversal."""
    clean = rel_path.strip()
    if not clean:
        raise ValueError("Le chemin relatif ne peut pas etre vide.")
    candidate = Path(clean)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Chemin relatif interdit : '{rel_path}'.")

    project_dir = manager.get_project_dir(project_id).resolve()
    target = (project_dir / candidate).resolve()
    if not target.is_relative_to(project_dir):
        raise ValueError("Chemin hors du dossier projet interdit.")
    if not target.is_file():
        raise FileNotFoundError(f"Fichier introuvable dans '{project_id}' : '{rel_path}'.")
    return target


def _make_file_node(
    project_id: str,
    project_dir: Path,
    file_path: Path,
    kind: FileNodeKind,
    entity_id: str | None = None,
    scene_id: str | None = None,
    meta: dict[str, object] | None = None,
) -> FileTreeNode:
    rel = file_path.relative_to(project_dir).as_posix()
    return FileTreeNode(
        id=f"{kind}:{rel}",
        name=file_path.name,
        kind=kind,
        rel_path=rel,
        project_id=project_id,
        entity_id=entity_id,
        scene_id=scene_id,
        mime_type=_guess_mime(file_path),
        size_bytes=file_path.stat().st_size,
        meta=meta or {},
    )


def _scene_references_entity(scene: SceneStateSchema, entity_id: str) -> bool:
    return any(inst.entity_id == entity_id for inst in scene.entities)


def _build_entity_branch(
    project_id: str,
    project_dir: Path,
    entity: EntitySchema,
    registry: EntityRegistry,
    scenes: list[SceneStateSchema],
    dirty_ids: set[str],
) -> FileTreeNode:
    entity_dir = registry.get_entity_dir(entity.entity_id)
    children: list[FileTreeNode] = []

    entity_json = entity_dir / EntityRegistry.ENTITY_FILENAME
    if entity_json.is_file():
        children.append(
            _make_file_node(
                project_id=project_id,
                project_dir=project_dir,
                file_path=entity_json,
                kind="entity",
                entity_id=entity.entity_id,
                meta={
                    "status": entity.status,
                    "category": entity.category,
                    "template_id": entity.rig_spec.template_id,
                },
            )
        )

    concept_dir = entity_dir / "concept_panel"
    if concept_dir.is_dir():
        concept_nodes: list[FileTreeNode] = []
        for img_path in sorted(concept_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
                concept_nodes.append(
                    _make_file_node(
                        project_id=project_id,
                        project_dir=project_dir,
                        file_path=img_path,
                        kind="concept_image",
                        entity_id=entity.entity_id,
                        meta={"selected": img_path.stem == entity.concept.selected_variation_id},
                    )
                )
        if concept_nodes:
            children.append(
                FileTreeNode(
                    id=f"folder:{entity.entity_id}:concept_panel",
                    name="concept_panel",
                    kind="folder",
                    project_id=project_id,
                    entity_id=entity.entity_id,
                    children=concept_nodes,
                )
            )

    refs_dir = entity_dir / "canonical_refs"
    if refs_dir.is_dir():
        ref_nodes: list[FileTreeNode] = []
        for img_path in sorted(refs_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
                ref_nodes.append(
                    _make_file_node(
                        project_id=project_id,
                        project_dir=project_dir,
                        file_path=img_path,
                        kind="canonical_ref",
                        entity_id=entity.entity_id,
                    )
                )
        if ref_nodes:
            children.append(
                FileTreeNode(
                    id=f"folder:{entity.entity_id}:canonical_refs",
                    name="canonical_refs",
                    kind="folder",
                    project_id=project_id,
                    entity_id=entity.entity_id,
                    children=ref_nodes,
                )
            )

    linked_scenes = [s for s in scenes if _scene_references_entity(s, entity.entity_id)]
    if linked_scenes:
        scene_nodes: list[FileTreeNode] = []
        for sc in linked_scenes:
            sc_path = project_dir / "scenes" / f"{sc.scene_id}.json"
            if sc_path.is_file():
                scene_nodes.append(
                    _make_file_node(
                        project_id=project_id,
                        project_dir=project_dir,
                        file_path=sc_path,
                        kind="scene",
                        entity_id=entity.entity_id,
                        scene_id=sc.scene_id,
                        meta={
                            "dirty": sc.scene_id in dirty_ids,
                            "framing": sc.camera.framing_preset,
                            "image_tag": sc.renpy_export.image_tag,
                        },
                    )
                )
        if scene_nodes:
            children.append(
                FileTreeNode(
                    id=f"folder:{entity.entity_id}:scenes",
                    name="scenes",
                    kind="folder",
                    project_id=project_id,
                    entity_id=entity.entity_id,
                    children=scene_nodes,
                )
            )

    return FileTreeNode(
        id=f"entity_dir:{entity.entity_id}",
        name=f"{entity.display_name} ({entity.entity_id})",
        kind="folder",
        rel_path=entity_dir.relative_to(project_dir).as_posix(),
        project_id=project_id,
        entity_id=entity.entity_id,
        meta={"status": entity.status, "category": entity.category},
        children=children,
    )


def _classify_export_kind(path: Path) -> FileNodeKind:
    ext = path.suffix.lower()
    if ext == ".rpy":
        return "rpy_script"
    if ext in (".webp", ".png", ".jpg", ".jpeg"):
        return "export_sprite"
    return "file"


def _build_export_folder(project_id: str, project_dir: Path, folder: Path) -> FileTreeNode:
    children: list[FileTreeNode] = []
    for entry in sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        if entry.is_dir():
            sub_node = _build_export_folder(project_id, project_dir, entry)
            if sub_node.children:
                children.append(sub_node)
        elif entry.is_file():
            children.append(
                _make_file_node(
                    project_id=project_id,
                    project_dir=project_dir,
                    file_path=entry,
                    kind=_classify_export_kind(entry),
                )
            )
    return FileTreeNode(
        id=f"folder:{folder.relative_to(project_dir).as_posix()}",
        name=folder.name,
        kind="folder",
        rel_path=folder.relative_to(project_dir).as_posix(),
        project_id=project_id,
        children=children,
    )


def build_project_tree(manager: ProjectManager, project_id: str) -> FileTreeNode:
    """Construit l'arborescence fichiers complete du projet pour le studio web."""
    project = manager.load_project(project_id)
    project_dir = manager.get_project_dir(project_id)

    registry = EntityRegistry(manager, project_id)
    entities = registry.list_entities()
    entity_hashes = {e.entity_id: e.entity_hash for e in entities}

    scene_store = SceneStore(manager, project_id)
    scenes = scene_store.list_scenes()
    dirty_ids = {
        s.scene_id
        for s in scene_store.find_dirty_scenes(
            current_style_hash=project.global_style.style_hash,
            current_entity_hashes=entity_hashes,
        )
    }

    root_children: list[FileTreeNode] = []

    project_yaml = project_dir / ProjectManager.PROJECT_FILENAME
    if project_yaml.is_file():
        root_children.append(
            _make_file_node(
                project_id=project_id,
                project_dir=project_dir,
                file_path=project_yaml,
                kind="project_config",
                meta={
                    "style_version": project.global_style.style_version,
                    "dirty_count": len(dirty_ids),
                },
            )
        )

    char_nodes = [
        _build_entity_branch(project_id, project_dir, ent, registry, scenes, dirty_ids)
        for ent in entities
        if ent.category == "character"
    ]
    root_children.append(
        FileTreeNode(
            id=f"folder:{project_id}:characters",
            name="Personnages",
            kind="folder",
            rel_path="entities",
            project_id=project_id,
            children=char_nodes,
        )
    )

    prop_nodes = [
        _build_entity_branch(project_id, project_dir, ent, registry, scenes, dirty_ids)
        for ent in entities
        if ent.category in ("prop", "decor")
    ]
    root_children.append(
        FileTreeNode(
            id=f"folder:{project_id}:props_decors",
            name="Accessoires & Decors",
            kind="folder",
            project_id=project_id,
            children=prop_nodes,
        )
    )

    all_scene_nodes: list[FileTreeNode] = []
    for sc in scenes:
        sc_path = scene_store.get_scene_path(sc.scene_id)
        if sc_path.is_file():
            primary_ent = sc.entities[0].entity_id if sc.entities else None
            all_scene_nodes.append(
                _make_file_node(
                    project_id=project_id,
                    project_dir=project_dir,
                    file_path=sc_path,
                    kind="scene",
                    entity_id=primary_ent,
                    scene_id=sc.scene_id,
                    meta={
                        "dirty": sc.scene_id in dirty_ids,
                        "framing": sc.camera.framing_preset,
                        "image_tag": sc.renpy_export.image_tag,
                    },
                )
            )
    root_children.append(
        FileTreeNode(
            id=f"folder:{project_id}:scenes",
            name="Scenes",
            kind="folder",
            rel_path="scenes",
            project_id=project_id,
            children=all_scene_nodes,
        )
    )

    export_root = project_dir / project.renpy_target.output_dir
    export_children = (
        _build_export_folder(project_id, project_dir, export_root).children
        if export_root.is_dir()
        else []
    )
    root_children.append(
        FileTreeNode(
            id=f"folder:{project_id}:exports",
            name="Exports Ren'Py",
            kind="folder",
            rel_path=project.renpy_target.output_dir,
            project_id=project_id,
            children=export_children,
        )
    )

    return FileTreeNode(
        id=f"project:{project_id}",
        name=project.name,
        kind="project",
        project_id=project_id,
        meta={
            "style_version": project.global_style.style_version,
            "dirty_count": len(dirty_ids),
        },
        children=root_children,
    )
