"""src/renderer/moderngl_backend.py — Moteur de rendu offscreen ModernGL (MRT sans AA)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, cast

import cv2
import moderngl
import numpy as np
from numpy.typing import NDArray

from src.core3d.math.projection import compute_projection_matrix, compute_view_matrix
from src.renderer.base import PosedSceneSnapshot, RenderPassBundle
from src.renderer.openpose_pass import render_openpose_pass
from src.renderer.palette import assign_palette
from src.schemas.config import HeadlessBackendType, PassType
from src.schemas.contracts import RenderPassMeta

UInt8Array = NDArray[np.uint8]
UInt16Array = NDArray[np.uint16]

_SHADERS_DIR = Path(__file__).resolve().parent / "shaders"
_ALL_PASSES: tuple[PassType, ...] = (
    "depth",
    "normal",
    "segmentation",
    "alpha",
    "openpose",
    "crease",
)


def _create_standalone_context(headless_backend: HeadlessBackendType) -> moderngl.Context:
    candidates: tuple[str | None, ...] = (
        ("egl", "osmesa", None) if headless_backend == "auto" else (headless_backend,)
    )
    errors: list[str] = []
    for backend in candidates:
        try:
            if backend is None:
                return moderngl.create_standalone_context()
            ctx_factory = cast(Any, moderngl.create_standalone_context)
            return cast(moderngl.Context, ctx_factory(backend=backend))
        except Exception as exc:
            errors.append(f"{backend}: {type(exc).__name__}({exc})")
    raise RuntimeError(
        "Impossible d'initialiser un contexte OpenGL headless ModernGL : " + "; ".join(errors)
    )


def _extract_crease_pass(
    depth_u16: UInt16Array,
    normal_rgb: UInt8Array,
    alpha_u8: UInt8Array,
) -> UInt8Array:
    """Extrait les contours geometriques depuis profondeur, normales et silhouette."""
    depth_f = depth_u16.astype(np.float32) / 65535.0
    grad_dx = cv2.Sobel(depth_f, cv2.CV_32F, 1, 0, ksize=3)
    grad_dy = cv2.Sobel(depth_f, cv2.CV_32F, 0, 1, ksize=3)
    depth_edge = np.sqrt(grad_dx * grad_dx + grad_dy * grad_dy)

    normal_f = normal_rgb.astype(np.float32) / 255.0
    nx_gx = cv2.Sobel(normal_f[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
    nx_gy = cv2.Sobel(normal_f[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
    ny_gx = cv2.Sobel(normal_f[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)
    ny_gy = cv2.Sobel(normal_f[:, :, 1], cv2.CV_32F, 0, 1, ksize=3)
    normal_edge = np.sqrt(nx_gx * nx_gx + nx_gy * nx_gy + ny_gx * ny_gx + ny_gy * ny_gy)

    alpha_f = alpha_u8.astype(np.float32) / 255.0
    ax = cv2.Sobel(alpha_f, cv2.CV_32F, 1, 0, ksize=3)
    ay = cv2.Sobel(alpha_f, cv2.CV_32F, 0, 1, ksize=3)
    sil_edge = np.sqrt(ax * ax + ay * ay)

    combined = np.clip(depth_edge * 2.5 + normal_edge * 0.45 + sil_edge * 0.65, 0.0, 1.0)
    return cast(UInt8Array, (combined * 255.0).astype(np.uint8))


class ModernGLPassRenderer:
    """Moteur de rendu offscreen multi-cibles produisant les passes alignees 3D."""

    name = "moderngl"

    def __init__(self, headless_backend: HeadlessBackendType = "auto") -> None:
        self.headless_backend: HeadlessBackendType = headless_backend
        self.ctx: moderngl.Context = _create_standalone_context(headless_backend)
        vert_src = (_SHADERS_DIR / "geometry.vert").read_text(encoding="utf-8")
        frag_src = (_SHADERS_DIR / "geometry.frag").read_text(encoding="utf-8")
        self.program: moderngl.Program = self.ctx.program(
            vertex_shader=vert_src,
            fragment_shader=frag_src,
        )

    def __enter__(self) -> ModernGLPassRenderer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        self.release()
        return False

    def release(self) -> None:
        """Libere les ressources OpenGL du contexte."""
        self.program.release()
        self.ctx.release()

    def render(
        self,
        snapshot: PosedSceneSnapshot,
        passes: Sequence[PassType] | None = None,
    ) -> RenderPassBundle:
        """Rend toutes les passes demandees pour un instantane pose de scene."""
        requested: list[PassType] = list(passes) if passes is not None else list(_ALL_PASSES)
        requested_set = set(requested)

        cam = snapshot.camera
        width, height = cam.resolution
        aspect = float(width) / float(height)
        view_mat = compute_view_matrix(cam.position, cam.look_at)
        proj_mat = compute_projection_matrix(cam.fov_y_deg, aspect, cam.near, cam.far)

        palette = assign_palette([entry.key for entry in snapshot.meshes])

        # Framebuffer multi-cibles (zero MSAA, zero blending pour Color ID exact)
        tex_depth = self.ctx.texture((width, height), components=4, dtype="f4")
        tex_normal = self.ctx.texture((width, height), components=4, dtype="f1")
        tex_seg = self.ctx.texture((width, height), components=4, dtype="f1")
        tex_seg.filter = (moderngl.NEAREST, moderngl.NEAREST)
        depth_rb = self.ctx.depth_renderbuffer((width, height))
        fbo = self.ctx.framebuffer(
            color_attachments=[tex_depth, tex_normal, tex_seg],
            depth_attachment=depth_rb,
        )

        try:
            fbo.use()
            self.ctx.viewport = (0, 0, width, height)
            self.ctx.disable(moderngl.BLEND)
            self.ctx.enable(moderngl.DEPTH_TEST)
            fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

            u_view = cast(moderngl.Uniform, self.program["u_view"])
            u_proj = cast(moderngl.Uniform, self.program["u_proj"])
            u_seg = cast(moderngl.Uniform, self.program["u_seg_color"])
            u_view.write(np.ascontiguousarray(view_mat.T, dtype=np.float32).tobytes())
            u_proj.write(np.ascontiguousarray(proj_mat.T, dtype=np.float32).tobytes())

            for entry in snapshot.meshes:
                mesh = entry.mesh
                if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                    continue
                verts = np.asarray(mesh.vertices, dtype=np.float32)
                norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
                interleaved = np.ascontiguousarray(np.hstack([verts, norms]), dtype=np.float32)
                indices = np.ascontiguousarray(mesh.faces, dtype=np.int32)

                r_col, g_col, b_col = palette[entry.key]
                u_seg.value = (r_col / 255.0, g_col / 255.0, b_col / 255.0)

                vbo = self.ctx.buffer(interleaved.tobytes())
                ibo = self.ctx.buffer(indices.tobytes())
                vao = self.ctx.vertex_array(
                    self.program,
                    [(vbo, "3f 3f", "in_position", "in_normal")],
                    index_buffer=ibo,
                )
                try:
                    vao.render(moderngl.TRIANGLES)
                finally:
                    vao.release()
                    ibo.release()
                    vbo.release()

            # Lecture et retournement vertical (OpenGL bas-gauche -> image haut-gauche)
            raw_depth = np.frombuffer(tex_depth.read(), dtype=np.float32).reshape(height, width, 4)[
                ::-1, :, :
            ]
            raw_normal = np.frombuffer(tex_normal.read(), dtype=np.uint8).reshape(height, width, 4)[
                ::-1, :, :3
            ].copy()
            raw_seg = np.frombuffer(tex_seg.read(), dtype=np.uint8).reshape(height, width, 4)[
                ::-1, :, :3
            ].copy()
        finally:
            fbo.release()
            depth_rb.release()
            tex_seg.release()
            tex_normal.release()
            tex_depth.release()

        fg_mask = raw_depth[:, :, 3] > 0.5
        alpha_u8 = np.where(fg_mask, np.uint8(255), np.uint8(0))

        depth_u16 = np.zeros((height, width), dtype=np.uint16)
        if np.any(fg_mask):
            lin_d = raw_depth[:, :, 0]
            d_min = float(lin_d[fg_mask].min())
            d_max = float(lin_d[fg_mask].max())
            if d_max - d_min < 1e-6:
                depth_u16[fg_mask] = 65535
            else:
                norm_d = 1.0 - (lin_d[fg_mask] - d_min) / (d_max - d_min)
                scaled = np.round(6553.0 + norm_d * (65535.0 - 6553.0))
                depth_u16[fg_mask] = np.clip(scaled, 6553, 65535).astype(np.uint16)

        normal_rgb = np.where(fg_mask[:, :, None], raw_normal, np.uint8(0))
        segmentation_rgb = np.where(fg_mask[:, :, None], raw_seg, np.uint8(0))

        openpose_rgb = (
            render_openpose_pass(snapshot.graphs, cam) if "openpose" in requested_set else None
        )
        crease_u8 = (
            _extract_crease_pass(depth_u16, normal_rgb, alpha_u8)
            if "crease" in requested_set
            else None
        )

        meta = RenderPassMeta(
            scene_id=snapshot.scene_id,
            width=width,
            height=height,
            passes_present=requested,
            segmentation_palette=palette,
        )
        return RenderPassBundle(
            meta=meta,
            depth_u16=depth_u16 if "depth" in requested_set else None,
            normal_rgb=normal_rgb if "normal" in requested_set else None,
            segmentation_rgb=segmentation_rgb if "segmentation" in requested_set else None,
            alpha_u8=alpha_u8 if "alpha" in requested_set else None,
            openpose_rgb=openpose_rgb,
            crease_u8=crease_u8,
        )
