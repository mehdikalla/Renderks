"""src/core3d/procedural/templates/props.py — Archetypes d'accessoires et decors."""

from __future__ import annotations

from src.schemas.entity import MorphologicalParams
from src.schemas.kinematics import (
    BalanceHeuristicConfig,
    CollisionHeuristicConfig,
    GroundingHeuristicConfig,
    HeuristicsConfig,
    JointSpec,
    KinematicGraphSchema,
    KinematicNodeSchema,
    ProxyGeometrySpec,
    SocketSpec,
)


def build_prop_rigid(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
    length_m: float = 0.85,
    radius_m: float = 0.025,
) -> KinematicGraphSchema:
    """Genere un accessoire rigide (ex: epee, parapluie, baton) pret pour un socket."""
    effective_len = morphology.height_m if morphology is not None else length_m
    nodes = [
        KinematicNodeSchema(
            node_id="prop_root",
            parent_id=None,
            semantic_tag="prop.handle",
            joint=JointSpec(type="FREE"),
            proxy_geometry=ProxyGeometrySpec(
                kind="tapered_capsule",
                params={
                    "length": effective_len,
                    "radius_start": radius_m,
                    "radius_end": radius_m * 0.65,
                    "direction": [0.0, 1.0, 0.0],
                },
            ),
            mass_kg=1.0,
            sockets=[
                SocketSpec(
                    socket_id="prop_grip",
                    allowed_categories=["prop"],
                    local_translation=(0.0, 0.0, 0.0),
                )
            ],
        ),
        KinematicNodeSchema(
            node_id="prop_tip",
            parent_id="prop_root",
            semantic_tag="prop.tip",
            joint=JointSpec(type="FIXED", rest_translation=(0.0, effective_len, 0.0)),
            proxy_geometry=ProxyGeometrySpec(kind="none"),
            mass_kg=0.0,
        ),
    ]
    heuristics = HeuristicsConfig(
        grounding=GroundingHeuristicConfig(enabled=False),
        balance=BalanceHeuristicConfig(enabled=False),
        collision=CollisionHeuristicConfig(enabled=False),
    )
    return KinematicGraphSchema(
        graph_id=graph_id,
        root_node_id="prop_root",
        nodes=nodes,
        heuristics=heuristics,
    )


def build_prop_articulated(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
    num_segments: int = 3,
    segment_length_m: float = 0.25,
) -> KinematicGraphSchema:
    """Genere un accessoire articule en chaine (ex: eventail, lampe de bureau, chaine)."""
    seg_len = (
        morphology.height_m / max(1, num_segments) if morphology is not None else segment_length_m
    )
    nodes: list[KinematicNodeSchema] = [
        KinematicNodeSchema(
            node_id="seg_0",
            parent_id=None,
            semantic_tag="prop.base",
            joint=JointSpec(type="FREE"),
            proxy_geometry=ProxyGeometrySpec(
                kind="tapered_capsule",
                params={
                    "length": seg_len,
                    "radius_start": 0.03,
                    "radius_end": 0.025,
                    "direction": [0.0, 1.0, 0.0],
                },
            ),
            mass_kg=0.5,
        )
    ]

    for idx in range(1, max(2, num_segments)):
        nodes.append(
            KinematicNodeSchema(
                node_id=f"seg_{idx}",
                parent_id=f"seg_{idx - 1}",
                semantic_tag=f"prop.segment_{idx}",
                joint=JointSpec(
                    type="REVOLUTE",
                    rest_translation=(0.0, seg_len, 0.0),
                    axis=(1.0, 0.0, 0.0),
                    angle_bounds_rad=(-2.2, 2.2),
                ),
                proxy_geometry=ProxyGeometrySpec(
                    kind="tapered_capsule",
                    params={
                        "length": seg_len,
                        "radius_start": 0.025,
                        "radius_end": 0.02,
                        "direction": [0.0, 1.0, 0.0],
                    },
                ),
                mass_kg=0.3,
            )
        )

    heuristics = HeuristicsConfig(
        grounding=GroundingHeuristicConfig(enabled=False),
        balance=BalanceHeuristicConfig(enabled=False),
        collision=CollisionHeuristicConfig(enabled=False),
    )
    return KinematicGraphSchema(
        graph_id=graph_id,
        root_node_id="seg_0",
        nodes=nodes,
        heuristics=heuristics,
    )


def build_decor_stage(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
    width_m: float = 4.0,
    depth_m: float = 4.0,
    wall_height_m: float = 2.8,
) -> KinematicGraphSchema:
    """Genere une scene de decor minimale (sol + mur de fond + socket floor_anchor)."""
    w = width_m
    d = depth_m
    wall_h = morphology.height_m if morphology is not None else wall_height_m
    nodes = [
        KinematicNodeSchema(
            node_id="stage_floor",
            parent_id=None,
            semantic_tag="decor.floor",
            joint=JointSpec(type="FIXED"),
            proxy_geometry=ProxyGeometrySpec(
                kind="box",
                params={"extents": [w, 0.05, d], "offset": [0.0, -0.025, 0.0]},
            ),
            mass_kg=0.0,
            sockets=[
                SocketSpec(
                    socket_id="floor_anchor",
                    allowed_categories=["character", "prop"],
                    local_translation=(0.0, 0.0, 0.0),
                )
            ],
        ),
        KinematicNodeSchema(
            node_id="stage_backwall",
            parent_id="stage_floor",
            semantic_tag="decor.wall",
            joint=JointSpec(type="FIXED", rest_translation=(0.0, 0.0, -0.5 * d)),
            proxy_geometry=ProxyGeometrySpec(
                kind="box",
                params={"extents": [w, wall_h, 0.1], "offset": [0.0, 0.5 * wall_h, -0.05]},
            ),
            mass_kg=0.0,
        ),
    ]
    heuristics = HeuristicsConfig(
        grounding=GroundingHeuristicConfig(enabled=False),
        balance=BalanceHeuristicConfig(enabled=False),
        collision=CollisionHeuristicConfig(enabled=False),
    )
    return KinematicGraphSchema(
        graph_id=graph_id,
        root_node_id="stage_floor",
        nodes=nodes,
        heuristics=heuristics,
    )
