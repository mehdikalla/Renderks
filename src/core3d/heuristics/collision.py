"""src/core3d/heuristics/collision.py — Detection d'auto-collision capsule-capsule."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.core3d.graph.dag import KinematicGraph
from src.core3d.graph.fk import compute_world_transforms
from src.core3d.math.transforms import normalize_vec
from src.schemas.contracts import HeuristicIssue

FloatArray = NDArray[np.float64]


def segment_segment_distance(
    p0: FloatArray,
    p1: FloatArray,
    q0: FloatArray,
    q1: FloatArray,
) -> tuple[float, FloatArray, FloatArray]:
    """Calcule la distance minimale et les points les plus proches entre deux segments 3D."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-12

    if a <= eps and e <= eps:
        return float(np.linalg.norm(p0 - q0)), p0.copy(), q0.copy()

    if a <= eps:
        s = 0.0
        t = max(0.0, min(1.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = max(0.0, min(1.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom != 0.0:
                s = max(0.0, min(1.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(0.0, min(1.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(0.0, min(1.0, (b - c) / a))

    c1 = p0 + s * d1
    c2 = q0 + t * d2
    return float(np.linalg.norm(c1 - c2)), c1, c2


def _extract_node_capsule(
    graph: KinematicGraph,
    node_id: str,
    world_mat: FloatArray,
) -> tuple[FloatArray, FloatArray, float] | None:
    spec = graph.nodes[node_id].proxy_geometry
    params = spec.params
    origin = world_mat[:3, 3]
    rot = world_mat[:3, :3]

    if spec.kind == "tapered_capsule":
        length = float(params.get("length", 0.2))
        r0 = float(params.get("radius_start", 0.03))
        r1 = float(params.get("radius_end", 0.03))
        direction = normalize_vec(params.get("direction", (0.0, -1.0, 0.0)))
        p1 = origin + rot @ (direction * length)
        return origin.copy(), p1, 0.5 * (r0 + r1)

    if spec.kind == "sculpted_loft":
        rings = params.get("rings", [])
        if len(rings) >= 2:
            ys = [float(r[0]) for r in rings]
            radii = [0.5 * (float(r[1]) + float(r[2])) for r in rings]
            y_min, y_max = min(ys), max(ys)
            avg_r = float(np.mean(radii))
            direction = normalize_vec(params.get("direction", (0.0, 1.0, 0.0)))
            if float(np.linalg.norm(direction)) < 1e-8:
                direction = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            p0 = origin + rot @ (direction * y_min)
            p1 = origin + rot @ (direction * y_max)
            return p0, p1, avg_r
        return None

    if spec.kind == "head_landmarks":
        hh = float(params.get("head_height", 0.22))
        hw = float(params.get("head_width", 0.16))
        p0 = origin + rot @ np.array([0.0, 0.2 * hh, 0.0], dtype=np.float64)
        p1 = origin + rot @ np.array([0.0, 0.8 * hh, 0.0], dtype=np.float64)
        return p0, p1, 0.45 * hw

    if spec.kind == "hand_mitten":
        scale = float(params.get("scale", 1.0))
        p0 = origin + rot @ np.array([0.0, -0.02 * scale, 0.0], dtype=np.float64)
        p1 = origin + rot @ np.array([0.0, -0.14 * scale, 0.0], dtype=np.float64)
        return p0, p1, 0.032 * scale

    if spec.kind == "sphere":
        offset = np.asarray(params.get("offset", [0.0, 0.0, 0.0]), dtype=np.float64)
        center = origin + rot @ offset
        return center, center, float(params.get("radius", 0.05))

    return None


class CollisionAvoidanceHeuristic:
    """Detecte les auto-collisions entre capsules proxy non adjacentes."""

    name = "collision"

    def apply(self, graph: KinematicGraph) -> list[HeuristicIssue]:
        cfg = graph.schema.heuristics.collision
        if not cfg.enabled:
            return []

        transforms = compute_world_transforms(graph)
        capsules: list[tuple[str, FloatArray, FloatArray, float]] = []
        for nid in graph.topo_order:
            # Les volumes cosmetiques (cheveux, vetements) ne sont pas des collisions osseuses
            if nid == "hair_volume" or nid.startswith("outfit_"):
                continue
            cap = _extract_node_capsule(graph, nid, transforms[nid])
            if cap is not None:
                capsules.append((nid, cap[0], cap[1], cap[2]))

        issues: list[HeuristicIssue] = []
        n_caps = len(capsules)
        for i in range(n_caps):
            nid_a, p0, p1, r_a = capsules[i]
            for j in range(i + 1, n_caps):
                nid_b, q0, q1, r_b = capsules[j]
                dist_graph = graph.graph_distance(nid_a, nid_b)
                if dist_graph != -1 and dist_graph <= cfg.ignore_adjacent_depth:
                    continue

                dist_3d, _, _ = segment_segment_distance(p0, p1, q0, q1)
                min_allowed = r_a + r_b + cfg.margin_m
                if dist_3d < min_allowed:
                    penetration = min_allowed - dist_3d
                    issues.append(
                        HeuristicIssue(
                            rule_name=self.name,
                            severity="warning",
                            message=(
                                f"Auto-collision detectee entre '{nid_a}' et '{nid_b}' "
                                f"(penetration {penetration:.3f} m)."
                            ),
                            affected_nodes=[nid_a, nid_b],
                        )
                    )

        return issues
