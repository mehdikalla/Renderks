"""src/core3d/graph/dag.py — Representation runtime du graphe cinematique DAG."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.core3d.graph.joints import clamp_joint_rotation, clamp_joint_translation
from src.core3d.math.transforms import compose_se3, normalize_quat
from src.schemas.kinematics import KinematicGraphSchema, KinematicNodeSchema, QuatXYZW

FloatArray = NDArray[np.float64]


class KinematicGraph:
    """Graphe cinematique acyclique mutable (etat articulaire local + transformation racine)."""

    def __init__(self, schema: KinematicGraphSchema) -> None:
        self.schema = schema
        self.nodes: dict[str, KinematicNodeSchema] = {n.node_id: n for n in schema.nodes}
        self.children: dict[str, list[str]] = {n.node_id: [] for n in schema.nodes}
        for node in schema.nodes:
            if node.parent_id is not None:
                self.children[node.parent_id].append(node.node_id)

        self.topo_order: list[str] = self._compute_topo_order()
        self.world_root_transform: FloatArray = np.eye(4, dtype=np.float64)
        self.local_rotations: dict[str, FloatArray] = {}
        self.local_translations: dict[str, FloatArray] = {}
        self.reset_pose()

    def _compute_topo_order(self) -> list[str]:
        in_degree: dict[str, int] = {
            nid: (0 if node.parent_id is None else 1) for nid, node in self.nodes.items()
        }
        queue: deque[str] = deque(nid for nid, deg in in_degree.items() if deg == 0)
        order: list[str] = []
        while queue:
            current = queue.popleft()
            order.append(current)
            for child_id in self.children[current]:
                in_degree[child_id] -= 1
                if in_degree[child_id] == 0:
                    queue.append(child_id)
        if len(order) != len(self.nodes):
            raise ValueError("Le graphe cinematique contient un cycle.")
        return order

    def reset_pose(self) -> None:
        """Reinitialise toutes les articulations a leur pose de repos (delta identite)."""
        self.world_root_transform = np.eye(4, dtype=np.float64)
        self.local_rotations = {
            nid: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) for nid in self.nodes
        }
        self.local_translations = {
            nid: np.zeros(3, dtype=np.float64) for nid in self.nodes
        }

    def set_root_transform(
        self,
        translation: ArrayLike,
        rotation_xyzw: ArrayLike = (0.0, 0.0, 0.0, 1.0),
    ) -> None:
        """Definit la transformation monde 4x4 du repere racine du rig."""
        self.world_root_transform = compose_se3(translation, normalize_quat(rotation_xyzw))

    def set_joint_rotation(
        self,
        node_id: str,
        quat_xyzw: ArrayLike,
        clamp: bool = True,
    ) -> FloatArray:
        """Applique une rotation locale sur le noeud, avec projection optionnelle sur bornes."""
        if node_id not in self.nodes:
            raise KeyError(f"Noeud '{node_id}' absent du graphe cinematique.")
        spec = self.nodes[node_id].joint
        q = clamp_joint_rotation(spec, quat_xyzw) if clamp else normalize_quat(quat_xyzw)
        self.local_rotations[node_id] = q
        return q.copy()

    def set_joint_translation(
        self,
        node_id: str,
        delta_t: ArrayLike,
        clamp: bool = True,
    ) -> FloatArray:
        """Applique une translation locale delta sur le noeud."""
        if node_id not in self.nodes:
            raise KeyError(f"Noeud '{node_id}' absent du graphe cinematique.")
        spec = self.nodes[node_id].joint
        t = (
            clamp_joint_translation(spec, delta_t)
            if clamp
            else np.asarray(delta_t, dtype=np.float64).reshape(3).copy()
        )
        self.local_translations[node_id] = t
        return t.copy()

    def get_chain(
        self,
        target_node_id: str,
        stop_at_node_id: str | None = None,
    ) -> list[str]:
        """Retourne la chaine ordonnee [racine/stop -> ... -> cible] dans le DAG."""
        if target_node_id not in self.nodes:
            raise KeyError(f"Noeud cible '{target_node_id}' absent du graphe.")
        chain: list[str] = []
        current: str | None = target_node_id
        while current is not None:
            chain.append(current)
            if stop_at_node_id is not None and current == stop_at_node_id:
                break
            current = self.nodes[current].parent_id
        chain.reverse()
        return chain

    def graph_distance(self, node_a: str, node_b: str) -> int:
        """Calcule la distance en aretes entre deux noeuds (ou -1 s'ils sont deconnectes)."""
        if node_a not in self.nodes or node_b not in self.nodes:
            raise KeyError(f"Noeud inconnu dans graph_distance({node_a}, {node_b}).")
        if node_a == node_b:
            return 0
        visited: set[str] = {node_a}
        queue: deque[tuple[str, int]] = deque([(node_a, 0)])
        while queue:
            cur, dist = queue.popleft()
            neighbors = list(self.children[cur])
            parent_id = self.nodes[cur].parent_id
            if parent_id is not None:
                neighbors.append(parent_id)
            for nxt in neighbors:
                if nxt == node_b:
                    return dist + 1
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))
        return -1

    def clone(self) -> KinematicGraph:
        """Cree une copie profonde independante du graphe et de son etat articulaire."""
        copy_graph = KinematicGraph(self.schema)
        copy_graph.world_root_transform = self.world_root_transform.copy()
        copy_graph.local_rotations = {k: v.copy() for k, v in self.local_rotations.items()}
        copy_graph.local_translations = {k: v.copy() for k, v in self.local_translations.items()}
        return copy_graph

    def get_all_rotations_xyzw(self) -> dict[str, QuatXYZW]:
        """Exporte toutes les rotations locales courantes sous forme de tuples (x, y, z, w)."""
        return {
            nid: (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            for nid, q in self.local_rotations.items()
        }
