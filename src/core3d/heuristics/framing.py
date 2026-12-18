"""src/core3d/heuristics/framing.py — Calcul deterministe des cadrages camera Ren'Py."""

from __future__ import annotations

import math

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_positions
from src.schemas.scene import CameraSpec, FramingPreset


def compute_renpy_camera(
    graph: KinematicGraph,
    preset: FramingPreset,
    resolution: tuple[int, int] = (1024, 1024),
    fov_y_deg: float = 35.0,
    target_instance_id: str | None = None,
) -> CameraSpec:
    """Calcule une CameraSpec calibree sur les bornes reelles du graphe pose."""
    positions = compute_world_positions(graph)
    if not positions:
        return CameraSpec(
            framing_preset=preset,
            target_instance_id=target_instance_id,
            resolution=resolution,
            fov_y_deg=fov_y_deg,
        )

    xs = [float(p[0]) for p in positions.values()]
    ys = [float(p[1]) for p in positions.values()]
    zs = [float(p[2]) for p in positions.values()]

    center_x = 0.5 * (min(xs) + max(xs))
    center_z = 0.5 * (min(zs) + max(zs))
    y_min = min(ys)
    y_max = max(ys)

    # Estimation du sommet du crane (head + hauteur de tete si disponible)
    head_y = (
        float(positions["head"][1])
        if "head" in positions
        else (y_min + 0.87 * max(y_max - y_min, 0.2))
    )
    head_h = 0.22
    if "head" in graph.nodes:
        head_h = float(graph.nodes["head"].proxy_geometry.params.get("head_height", 0.22))
    crown_y = max(y_max, head_y + head_h)
    eye_y = head_y + 0.55 * head_h
    total_h = max(crown_y - y_min, 0.4)

    if preset == "closeup":
        view_h = max(head_h * 1.9, 0.38)
        look_y = eye_y - 0.03 * head_h
        azimuth_deg = 0.0
    elif preset in ("bust", "custom"):
        view_h = max(0.36 * total_h, 0.58)
        look_y = eye_y - 0.30 * view_h
        azimuth_deg = 0.0
    elif preset == "waist":
        view_h = max(0.58 * total_h, 0.92)
        look_y = crown_y - 0.46 * view_h
        azimuth_deg = 0.0
    elif preset == "three_quarter":
        view_h = max(1.12 * total_h, 1.2)
        look_y = y_min + 0.50 * total_h
        azimuth_deg = 25.0
    else:  # full_body
        view_h = max(1.14 * total_h, 1.2)
        look_y = y_min + 0.50 * total_h
        azimuth_deg = 0.0

    half_fov = math.radians(fov_y_deg) * 0.5
    distance = (0.5 * view_h) / max(math.tan(half_fov), 1e-4)
    az_rad = math.radians(azimuth_deg)

    cam_x = center_x + distance * math.sin(az_rad)
    cam_z = center_z + distance * math.cos(az_rad)
    cam_y = look_y

    return CameraSpec(
        framing_preset=preset,
        target_instance_id=target_instance_id,
        position=(cam_x, cam_y, cam_z),
        look_at=(center_x, look_y, center_z),
        fov_y_deg=fov_y_deg,
        near=max(0.05, distance * 0.05),
        far=max(20.0, distance * 4.0),
        resolution=resolution,
    )
