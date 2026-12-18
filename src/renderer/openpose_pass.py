"""src/renderer/openpose_pass.py — Projection mathematique 3D -> 2D du squelette OpenPose."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.math.projection import project_points_3d_to_2d
from src.schemas.scene import CameraSpec

UInt8Array = NDArray[np.uint8]

_LIMBS: tuple[tuple[str, str, tuple[int, int, int]], ...] = (
    ("neck", "head_nose", (0, 0, 255)),
    ("neck", "shoulder_r", (255, 85, 0)),
    ("shoulder_r", "elbow_r", (255, 170, 0)),
    ("elbow_r", "hand_r", (255, 255, 0)),
    ("neck", "shoulder_l", (85, 255, 0)),
    ("shoulder_l", "elbow_l", (0, 255, 85)),
    ("elbow_l", "hand_l", (0, 255, 170)),
    ("neck", "hip_r", (0, 170, 255)),
    ("hip_r", "knee_r", (0, 85, 255)),
    ("knee_r", "ankle_r", (0, 0, 255)),
    ("neck", "hip_l", (85, 0, 255)),
    ("hip_l", "knee_l", (170, 0, 255)),
    ("knee_l", "ankle_l", (255, 0, 255)),
    ("head_nose", "eye_r", (255, 0, 170)),
    ("head_nose", "eye_l", (255, 0, 85)),
    ("eye_r", "ear_r", (255, 85, 170)),
    ("eye_l", "ear_l", (170, 85, 255)),
)

_CORE_JOINTS: tuple[str, ...] = (
    "neck",
    "shoulder_r",
    "elbow_r",
    "hand_r",
    "shoulder_l",
    "elbow_l",
    "hand_l",
    "hip_r",
    "knee_r",
    "ankle_r",
    "hip_l",
    "knee_l",
    "ankle_l",
)


def render_openpose_pass(
    graphs: dict[str, KinematicGraph],
    camera: CameraSpec,
) -> UInt8Array:
    """Genere la passe OpenPose 2D par projection exacte des articulations 3D."""
    width, height = camera.resolution
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    line_thickness = max(2, round(min(width, height) / 180))
    joint_radius = max(3, round(min(width, height) / 140))

    for graph in graphs.values():
        if "neck" not in graph.nodes or "head" not in graph.nodes:
            continue

        transforms = compute_world_transforms(graph)
        keypoints_3d: dict[str, NDArray[np.float64]] = {}
        for j_name in _CORE_JOINTS:
            if j_name in transforms:
                keypoints_3d[j_name] = transforms[j_name][:3, 3]

        # Reperes faciaux deterministes calcules dans le repere monde de la tete
        head_mat = transforms["head"]
        head_params = graph.nodes["head"].proxy_geometry.params
        hh = float(head_params.get("head_height", 0.22))
        hw = float(head_params.get("head_width", 0.16))
        hd = float(head_params.get("head_depth", 0.19))

        local_face = {
            "head_nose": np.array([0.0, 0.45 * hh, 0.52 * hd, 1.0], dtype=np.float64),
            "eye_r": np.array([-0.18 * hw, 0.54 * hh, 0.44 * hd, 1.0], dtype=np.float64),
            "eye_l": np.array([0.18 * hw, 0.54 * hh, 0.44 * hd, 1.0], dtype=np.float64),
            "ear_r": np.array([-0.48 * hw, 0.46 * hh, 0.0, 1.0], dtype=np.float64),
            "ear_l": np.array([0.48 * hw, 0.46 * hh, 0.0, 1.0], dtype=np.float64),
        }
        for fname, local_pt in local_face.items():
            keypoints_3d[fname] = (head_mat @ local_pt)[:3]

        ordered_names = list(keypoints_3d.keys())
        pts_arr = np.asarray([keypoints_3d[k] for k in ordered_names], dtype=np.float64)
        pixels, depths, _ = project_points_3d_to_2d(pts_arr, camera)

        projected: dict[str, tuple[int, int]] = {}
        for idx, name in enumerate(ordered_names):
            if float(depths[idx]) < camera.near or float(depths[idx]) > camera.far:
                continue
            px = int(round(float(pixels[idx, 0])))
            py = int(round(float(pixels[idx, 1])))
            projected[name] = (px, py)

        for src_name, dst_name, color in _LIMBS:
            if src_name in projected and dst_name in projected:
                cv2.line(
                    canvas,
                    projected[src_name],
                    projected[dst_name],
                    color,
                    thickness=line_thickness,
                    lineType=cv2.LINE_AA,
                )

        for pt in projected.values():
            cv2.circle(canvas, pt, joint_radius, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return canvas
