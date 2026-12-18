"""src/exporter/renpy_exporter.py — Exportateur de sprites alignes et scripts .rpy."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from PIL import Image

from src.exporter.anchor_aligner import align_sprite_to_renpy_canvas
from src.schemas.contracts import ExportedAssetEntry, ExportManifest, RenderResultMeta
from src.schemas.entity import EntitySchema
from src.schemas.project import ProjectSchema
from src.schemas.scene import SceneStateSchema
from src.utils.io_utils import ensure_dir, read_json, write_json_atomic

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
_ROLE_SUBDIRS: dict[str, str] = {
    "character_sprite": "images/characters",
    "prop_sprite": "images/props",
    "background": "images/bg",
}


def _atomic_write_rpy(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(".rpy.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class RenPyExporter:
    """Exporte les sprites alignes (.webp/.png), les scripts .rpy et le manifeste JSON."""

    name = "renpy"

    def __init__(self) -> None:
        self._jinja_env = Environment(
            loader=FileSystemLoader(str(_TEMPLATES_DIR)),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    def export_scene(
        self,
        render_result: RenderResultMeta,
        scene: SceneStateSchema,
        project: ProjectSchema,
        project_dir: Path,
        entities: list[EntitySchema],
        camera_view_height_m: float | None = None,
    ) -> ExportManifest:
        export_root = project_dir / project.renpy_target.output_dir
        ensure_dir(export_root)

        role_subdir = _ROLE_SUBDIRS.get(scene.renpy_export.asset_role, "images/misc")
        ext = project.renpy_target.image_format
        rel_path = f"{role_subdir}/{scene.scene_id}.{ext}"
        sprite_out = export_root / rel_path
        ensure_dir(sprite_out.parent)

        with Image.open(render_result.output_rgba_path) as src_img:
            aligned = align_sprite_to_renpy_canvas(
                src_img,
                target_config=project.renpy_target,
                anchor_alignment=scene.renpy_export.anchor_alignment,
                camera_view_height_m=camera_view_height_m,
            )
            if ext == "webp":
                aligned.save(sprite_out, format="WEBP", lossless=True, quality=100)
            else:
                aligned.save(sprite_out, format="PNG")

        manifest_path = export_root / "manifest_export.json"
        if manifest_path.is_file():
            manifest = ExportManifest.model_validate(read_json(manifest_path))
        else:
            manifest = ExportManifest(project_id=project.project_id)

        new_entry = ExportedAssetEntry(
            scene_id=scene.scene_id,
            scene_hash=scene.scene_hash,
            style_hash=project.global_style.style_hash,
            image_tag=scene.renpy_export.image_tag,
            sprite_rel_path=rel_path,
            used_seed=render_result.used_seed,
        )
        entries_by_scene = {e.scene_id: e for e in manifest.assets}
        entries_by_scene[scene.scene_id] = new_entry
        sorted_entries = [entries_by_scene[k] for k in sorted(entries_by_scene)]

        characters_ctx = []
        for ent in sorted(entities, key=lambda e: e.entity_id):
            if ent.category != "character":
                continue
            var_name = ent.renpy_meta.character_var or ent.entity_id.replace("-", "_")
            characters_ctx.append(
                {
                    "var_name": var_name,
                    "display_name": ent.display_name,
                    "who_color": ent.renpy_meta.name_color,
                }
            )

        chars_rpy = self._jinja_env.get_template("characters.rpy.j2").render(
            project_name=project.name,
            characters=characters_ctx,
        )
        imgs_rpy = self._jinja_env.get_template("images.rpy.j2").render(
            project_name=project.name,
            assets=[e.model_dump(mode="json") for e in sorted_entries],
        )

        _atomic_write_rpy(export_root / "characters.rpy", chars_rpy)
        _atomic_write_rpy(export_root / "images_renderks.rpy", imgs_rpy)

        updated_manifest = ExportManifest(
            project_id=project.project_id,
            exported_rpy_files=["characters.rpy", "images_renderks.rpy"],
            assets=sorted_entries,
        )
        write_json_atomic(manifest_path, updated_manifest.model_dump(mode="json"))
        return updated_manifest
