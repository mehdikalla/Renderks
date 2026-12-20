"""src/core3d/procedural/templates/humanoid.py — Archetypes proceduraux humanoides."""

from __future__ import annotations

import math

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


def _build_humanoid_rig(
    graph_id: str,
    morphology: MorphologicalParams,
    style_variant: str,
) -> KinematicGraphSchema:
    h = morphology.height_m
    head_h = min(0.24 * h, max(0.09 * h, h / morphology.head_to_body_ratio))
    if style_variant == "realistic":
        head_w = head_h * 0.70
        head_d = head_h * 0.84
        hand_scale = h / 1.72
        hip_curve = 1.18
        waist_curve = 0.78
        chest_curve = 0.90
        chest_front = 0.014 * h
    elif style_variant == "cartoon":
        head_w = head_h * 0.86
        head_d = head_h * 0.90
        hand_scale = h / 1.55
        hip_curve = 1.26
        waist_curve = 0.70
        chest_curve = 0.96
        chest_front = 0.020 * h
    else:
        head_w = head_h * 0.82
        head_d = head_h * 0.88
        hand_scale = h / 1.68
        hip_curve = 1.18
        waist_curve = 0.78
        chest_curve = 0.90
        chest_front = 0.014 * h

    ankle_h = 0.045 * h
    shin_len = 0.240 * h
    thigh_len = 0.245 * h
    pelvis_y = ankle_h + shin_len + thigh_len  # 0.530 * h -> pieds exactement a y = 0.0

    neck_len = 0.035 * h
    torso_len = max(0.18 * h, h - pelvis_y - head_h - neck_len)
    spine_lower_len = 0.38 * torso_len
    chest_len = 0.62 * torso_len

    shoulder_half = 0.5 * morphology.shoulder_width_ratio * h
    hip_half = 0.5 * morphology.hip_width_ratio * h
    upper_arm_len = 0.165 * h
    forearm_len = 0.145 * h

    nodes: list[KinematicNodeSchema] = [
        KinematicNodeSchema(
            node_id="pelvis",
            parent_id=None,
            semantic_tag="torso.pelvis",
            joint=JointSpec(type="FREE", rest_translation=(0.0, pelvis_y, 0.0)),
            proxy_geometry=ProxyGeometrySpec(
                kind="sculpted_loft",
                params={
                    "direction": [0.0, 1.0, 0.0],
                    "sections": 24,
                    "rings": [
                        [-0.035 * h, hip_half * 0.92, hip_half * 0.56, -0.008 * h],
                        [0.015 * h, hip_half * hip_curve, hip_half * 0.74, -0.012 * h],
                        [spine_lower_len * 0.55, hip_half * 1.06, hip_half * 0.66, -0.003 * h],
                        [spine_lower_len * 1.02, hip_half * 0.88, hip_half * 0.58, 0.0],
                    ],
                },
            ),
            mass_kg=11.0,
            sockets=[
                SocketSpec(
                    socket_id="back_holster",
                    allowed_categories=["prop"],
                    local_translation=(0.0, 0.08 * h, -0.10 * h),
                )
            ],
        ),
        KinematicNodeSchema(
            node_id="spine_lower",
            parent_id="pelvis",
            semantic_tag="torso.abdomen",
            joint=JointSpec(
                type="BALL_SOCKET",
                rest_translation=(0.0, spine_lower_len, 0.0),
                twist_axis=(0.0, 1.0, 0.0),
                twist_bounds_rad=(-0.55, 0.55),
                swing_cone_rad=(0.55, 0.50),
            ),
            proxy_geometry=ProxyGeometrySpec(
                kind="sculpted_loft",
                params={
                    "direction": [0.0, 1.0, 0.0],
                    "sections": 24,
                    "rings": [
                        [-0.01 * h, hip_half * 0.86, hip_half * 0.56, 0.0],
                        [chest_len * 0.18, hip_half * waist_curve, hip_half * 0.50, 0.004 * h],
                        [chest_len * 0.48, shoulder_half * 0.74, hip_half * 0.58, 0.006 * h],
                    ],
                },
            ),
            mass_kg=9.0,
        ),
        KinematicNodeSchema(
            node_id="chest",
            parent_id="spine_lower",
            semantic_tag="torso.chest",
            joint=JointSpec(
                type="BALL_SOCKET",
                rest_translation=(0.0, chest_len * 0.45, 0.0),
                twist_axis=(0.0, 1.0, 0.0),
                twist_bounds_rad=(-0.60, 0.60),
                swing_cone_rad=(0.55, 0.50),
            ),
            proxy_geometry=ProxyGeometrySpec(
                kind="sculpted_loft",
                params={
                    "direction": [0.0, 1.0, 0.0],
                    "sections": 24,
                    "rings": [
                        [-0.01 * h, shoulder_half * 0.72, hip_half * 0.56, 0.005 * h],
                        [
                            chest_len * 0.22,
                            shoulder_half * chest_curve,
                            hip_half * 0.72,
                            chest_front,
                        ],
                        [chest_len * 0.44, shoulder_half * 0.98, hip_half * 0.62, 0.006 * h],
                        [chest_len * 0.58, shoulder_half * 0.52, hip_half * 0.44, -0.002 * h],
                    ],
                },
            ),
            mass_kg=12.0,
        ),
        KinematicNodeSchema(
            node_id="neck",
            parent_id="chest",
            semantic_tag="head.neck",
            joint=JointSpec(
                type="BALL_SOCKET",
                rest_translation=(0.0, chest_len * 0.55, 0.0),
                twist_axis=(0.0, 1.0, 0.0),
                twist_bounds_rad=(-0.75, 0.75),
                swing_cone_rad=(0.50, 0.50),
            ),
            proxy_geometry=ProxyGeometrySpec(
                kind="sculpted_loft",
                params={
                    "direction": [0.0, 1.0, 0.0],
                    "sections": 20,
                    "rings": [
                        [-0.005 * h, 0.036 * h, 0.034 * h, 0.0],
                        [neck_len * 0.50, 0.029 * h, 0.028 * h, 0.002 * h],
                        [neck_len * 1.15, 0.028 * h, 0.028 * h, 0.004 * h],
                    ],
                },
            ),
            mass_kg=1.2,
        ),
        KinematicNodeSchema(
            node_id="head",
            parent_id="neck",
            semantic_tag="head.face",
            joint=JointSpec(
                type="BALL_SOCKET",
                rest_translation=(0.0, neck_len, 0.0),
                twist_axis=(0.0, 1.0, 0.0),
                twist_bounds_rad=(-1.10, 1.10),
                swing_cone_rad=(0.75, 0.70),
            ),
            proxy_geometry=ProxyGeometrySpec(
                kind="head_landmarks",
                params={
                    "head_height": head_h,
                    "head_width": head_w,
                    "head_depth": head_d,
                },
            ),
            mass_kg=4.2,
            sockets=[
                SocketSpec(
                    socket_id="head_top",
                    allowed_categories=["prop"],
                    local_translation=(0.0, head_h, 0.0),
                )
            ],
        ),
    ]

    # Bras gauche (+X) et droit (-X) en A-pose legere pour degagement anatomique
    a_pose_rad = math.radians(23.0 if style_variant == "cartoon" else 16.0)
    for side, x_sign in (("r", -1.0), ("l", 1.0)):
        half_ang = 0.5 * x_sign * a_pose_rad
        shoulder_rest_quat = (0.0, 0.0, math.sin(half_ang), math.cos(half_ang))
        nodes.extend(
            [
                KinematicNodeSchema(
                    node_id=f"shoulder_{side}",
                    parent_id="chest",
                    semantic_tag=f"arm_{side}.upper",
                    joint=JointSpec(
                        type="BALL_SOCKET",
                        rest_translation=(x_sign * shoulder_half, chest_len * 0.48, 0.0),
                        rest_rotation_xyzw=shoulder_rest_quat,
                        twist_axis=(0.0, -1.0, 0.0),
                        twist_bounds_rad=(-1.40, 1.40),
                        swing_cone_rad=(2.40, 2.20),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="sculpted_loft",
                        params={
                            "direction": [0.0, 1.0, 0.0],
                            "sections": 20,
                            "rings": [
                                [-upper_arm_len * 1.02, 0.022 * h, 0.022 * h, 0.0],
                                [-upper_arm_len * 0.55, 0.027 * h, 0.028 * h, 0.002 * h],
                                [-upper_arm_len * 0.14, 0.032 * h, 0.031 * h, 0.0],
                                [0.015 * h, 0.028 * h, 0.027 * h, 0.0],
                            ],
                        },
                    ),
                    mass_kg=1.8,
                ),
                KinematicNodeSchema(
                    node_id=f"elbow_{side}",
                    parent_id=f"shoulder_{side}",
                    semantic_tag=f"arm_{side}.forearm",
                    # En repere main droite Y-up +Z-front, rotation positive autour de -X
                    # flechit l'avant-bras vers +Z (jamais d'hyperextension en arriere)
                    joint=JointSpec(
                        type="REVOLUTE",
                        rest_translation=(0.0, -upper_arm_len, 0.0),
                        axis=(-1.0, 0.0, 0.0),
                        angle_bounds_rad=(0.0, 2.55),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="sculpted_loft",
                        params={
                            "direction": [0.0, 1.0, 0.0],
                            "sections": 20,
                            "rings": [
                                [-forearm_len * 1.02, 0.016 * h, 0.015 * h, 0.0],
                                [-forearm_len * 0.60, 0.020 * h, 0.019 * h, 0.0],
                                [-forearm_len * 0.22, 0.026 * h, 0.025 * h, 0.0],
                                [0.012 * h, 0.022 * h, 0.022 * h, 0.0],
                            ],
                        },
                    ),
                    mass_kg=1.2,
                ),
                KinematicNodeSchema(
                    node_id=f"hand_{side}",
                    parent_id=f"elbow_{side}",
                    semantic_tag=f"arm_{side}.hand",
                    joint=JointSpec(
                        type="UNIVERSAL",
                        rest_translation=(0.0, -forearm_len, 0.0),
                        axis=(1.0, 0.0, 0.0),
                        twist_axis=(0.0, 0.0, 1.0),
                        axis_1_bounds_rad=(-1.15, 1.15),
                        axis_2_bounds_rad=(-0.60, 0.60),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="hand_mitten",
                        params={"scale": hand_scale, "side": side},
                    ),
                    mass_kg=0.45,
                    sockets=[
                        SocketSpec(
                            socket_id=f"hand_{side}_grip",
                            allowed_categories=["prop"],
                            local_translation=(0.0, -0.05 * hand_scale, 0.02 * hand_scale),
                        )
                    ],
                ),
            ]
        )

    # Jambes gauche (+X) et droite (-X)
    for side, x_sign in (("r", -1.0), ("l", 1.0)):
        nodes.extend(
            [
                KinematicNodeSchema(
                    node_id=f"hip_{side}",
                    parent_id="pelvis",
                    semantic_tag=f"leg_{side}.thigh",
                    joint=JointSpec(
                        type="BALL_SOCKET",
                        rest_translation=(x_sign * hip_half, 0.0, 0.0),
                        twist_axis=(0.0, -1.0, 0.0),
                        twist_bounds_rad=(-0.80, 0.80),
                        swing_cone_rad=(1.90, 1.40),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="sculpted_loft",
                        params={
                            "direction": [0.0, 1.0, 0.0],
                            "sections": 22,
                            "rings": [
                                [-thigh_len * 1.02, 0.035 * h, 0.036 * h, 0.0],
                                [-thigh_len * 0.55, 0.046 * h, 0.049 * h, 0.002 * h],
                                [-thigh_len * 0.16, 0.056 * h, 0.058 * h, -0.003 * h],
                                [0.02 * h, 0.050 * h, 0.052 * h, 0.0],
                            ],
                        },
                    ),
                    mass_kg=6.5,
                ),
                KinematicNodeSchema(
                    node_id=f"knee_{side}",
                    parent_id=f"hip_{side}",
                    semantic_tag=f"leg_{side}.shin",
                    # Rotation positive autour de +X flechit le tibia vers -Z (arriere)
                    joint=JointSpec(
                        type="REVOLUTE",
                        rest_translation=(0.0, -thigh_len, 0.0),
                        axis=(1.0, 0.0, 0.0),
                        angle_bounds_rad=(0.0, 2.50),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="sculpted_loft",
                        params={
                            "direction": [0.0, 1.0, 0.0],
                            "sections": 22,
                            "rings": [
                                [-shin_len * 1.02, 0.023 * h, 0.025 * h, 0.0],
                                [-shin_len * 0.65, 0.029 * h, 0.031 * h, -0.003 * h],
                                [-shin_len * 0.30, 0.038 * h, 0.042 * h, -0.008 * h],
                                [0.015 * h, 0.034 * h, 0.035 * h, 0.0],
                            ],
                        },
                    ),
                    mass_kg=3.5,
                ),
                KinematicNodeSchema(
                    node_id=f"ankle_{side}",
                    parent_id=f"knee_{side}",
                    semantic_tag=f"leg_{side}.foot",
                    joint=JointSpec(
                        type="UNIVERSAL",
                        rest_translation=(0.0, -shin_len, 0.0),
                        axis=(1.0, 0.0, 0.0),
                        twist_axis=(0.0, 0.0, 1.0),
                        axis_1_bounds_rad=(-0.75, 0.85),
                        axis_2_bounds_rad=(-0.45, 0.45),
                    ),
                    proxy_geometry=ProxyGeometrySpec(
                        kind="sculpted_loft",
                        params={
                            "direction": [0.0, 1.0, 0.0],
                            "sections": 20,
                            "rings": [
                                [-ankle_h, 0.027 * h, 0.072 * h, 0.038 * h],
                                [-ankle_h * 0.50, 0.028 * h, 0.068 * h, 0.034 * h],
                                [-ankle_h * 0.10, 0.025 * h, 0.036 * h, 0.008 * h],
                                [0.004 * h, 0.023 * h, 0.024 * h, 0.0],
                            ],
                        },
                    ),
                    mass_kg=0.9,
                ),
                KinematicNodeSchema(
                    node_id=f"foot_{side}_sole",
                    parent_id=f"ankle_{side}",
                    semantic_tag=f"leg_{side}.sole",
                    joint=JointSpec(type="FIXED", rest_translation=(0.0, -ankle_h, 0.0)),
                    proxy_geometry=ProxyGeometrySpec(kind="none"),
                    mass_kg=0.0,
                ),
            ]
        )

    # Volume de coiffure galbe parametrable
    if morphology.hair_volume_preset != "none":
        hair_preset = morphology.hair_volume_preset
        if hair_preset == "long_back":
            hair_rings = [
                [-head_h * 1.05, head_w * 0.56, head_d * 0.22, -head_d * 0.42],
                [-head_h * 0.20, head_w * 0.62, head_d * 0.28, -head_d * 0.36],
                [head_h * 0.48, head_w * 0.58, head_d * 0.48, -head_d * 0.10],
                [head_h * 0.86, head_w * 0.50, head_d * 0.46, -head_d * 0.06],
                [head_h * 1.05, head_w * 0.24, head_d * 0.22, -head_d * 0.05],
            ]
        elif hair_preset == "bob_short":
            hair_rings = [
                [0.02 * head_h, head_w * 0.56, head_d * 0.46, -head_d * 0.10],
                [0.42 * head_h, head_w * 0.60, head_d * 0.52, -head_d * 0.08],
                [0.82 * head_h, head_w * 0.54, head_d * 0.48, -head_d * 0.06],
                [1.04 * head_h, head_w * 0.25, head_d * 0.24, -head_d * 0.05],
            ]
        else:
            hair_rings = [
                [0.24 * head_h, head_w * 0.55, head_d * 0.48, -head_d * 0.10],
                [0.60 * head_h, head_w * 0.58, head_d * 0.54, -head_d * 0.06],
                [0.92 * head_h, head_w * 0.49, head_d * 0.45, -head_d * 0.04],
                [1.06 * head_h, head_w * 0.22, head_d * 0.21, -head_d * 0.04],
            ]

        nodes.append(
            KinematicNodeSchema(
                node_id="hair_volume",
                parent_id="head",
                semantic_tag="head.hair",
                joint=JointSpec(type="FIXED"),
                proxy_geometry=ProxyGeometrySpec(
                    kind="sculpted_loft",
                    params={
                        "direction": [0.0, 1.0, 0.0],
                        "sections": 22,
                        "rings": hair_rings,
                    },
                ),
                mass_kg=0.2,
            )
        )

    # Enveloppe vestimentaire optionnelle ("none" = proxy anatomique nu sans couche extra)
    outfit = morphology.outfit_silhouette_preset
    if outfit in ("coat", "trench_coat"):
        nodes.append(
            KinematicNodeSchema(
                node_id="outfit_coat_shell",
                parent_id="pelvis",
                semantic_tag="torso.coat",
                joint=JointSpec(type="FIXED"),
                proxy_geometry=ProxyGeometrySpec(
                    kind="sculpted_loft",
                    params={
                        "direction": [0.0, 1.0, 0.0],
                        "sections": 24,
                        "rings": [
                            [-thigh_len * 0.85, hip_half * 1.56, hip_half * 1.08, -0.008 * h],
                            [-thigh_len * 0.42, hip_half * 1.38, hip_half * 0.94, -0.005 * h],
                            [0.015 * h, hip_half * 1.24, hip_half * 0.80, 0.0],
                        ],
                    },
                ),
                mass_kg=0.6,
            )
        )
    elif outfit == "skirt":
        nodes.append(
            KinematicNodeSchema(
                node_id="outfit_skirt_shell",
                parent_id="pelvis",
                semantic_tag="legs.skirt",
                joint=JointSpec(type="FIXED"),
                proxy_geometry=ProxyGeometrySpec(
                    kind="sculpted_loft",
                    params={
                        "direction": [0.0, 1.0, 0.0],
                        "sections": 24,
                        "rings": [
                            [-thigh_len * 0.68, hip_half * 1.62, hip_half * 1.18, -0.006 * h],
                            [-thigh_len * 0.34, hip_half * 1.40, hip_half * 0.98, -0.003 * h],
                            [0.015 * h, hip_half * 1.20, hip_half * 0.78, 0.0],
                        ],
                    },
                ),
                mass_kg=0.3,
            )
        )

    heuristics = HeuristicsConfig(
        grounding=GroundingHeuristicConfig(
            enabled=True,
            floor_y=0.0,
            contact_nodes=["foot_l_sole", "foot_r_sole"],
        ),
        balance=BalanceHeuristicConfig(
            enabled=True,
            max_com_offset_m=round(0.08 * (h / 1.68), 4),
            mode="warn_and_project",
        ),
        collision=CollisionHeuristicConfig(
            enabled=True,
            margin_m=0.012,
            ignore_adjacent_depth=2,
        ),
    )

    return KinematicGraphSchema(
        graph_id=graph_id,
        root_node_id="pelvis",
        nodes=nodes,
        heuristics=heuristics,
    )


def build_humanoid_anime(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
) -> KinematicGraphSchema:
    """Genere un rig humanoide anime deterministe avec bornes anatomiques et sockets."""
    morph = morphology or MorphologicalParams(height_m=1.66, head_to_body_ratio=6.8)
    return _build_humanoid_rig(graph_id=graph_id, morphology=morph, style_variant="anime")


def build_humanoid_realistic(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
) -> KinematicGraphSchema:
    """Genere un rig humanoide realiste (ratio 7.5 tetes par defaut)."""
    morph = morphology or MorphologicalParams(height_m=1.75, head_to_body_ratio=7.5)
    return _build_humanoid_rig(graph_id=graph_id, morphology=morph, style_variant="realistic")


def build_humanoid_cartoon(
    graph_id: str,
    morphology: MorphologicalParams | None = None,
) -> KinematicGraphSchema:
    """Genere un rig humanoide cartoon occidental expressif (ratio 6.0 tetes)."""
    morph = morphology or MorphologicalParams(
        height_m=1.64,
        head_to_body_ratio=6.0,
        shoulder_width_ratio=0.22,
        hip_width_ratio=0.23,
    )
    return _build_humanoid_rig(graph_id=graph_id, morphology=morph, style_variant="cartoon")
