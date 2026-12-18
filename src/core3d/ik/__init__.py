"""src/core3d/ik/__init__.py — Solveurs de cinematique inverse contraints."""

from src.core3d.ik.base import BaseIKSolver, IKConfig
from src.core3d.ik.ccd import CCDIKSolver
from src.core3d.ik.dls import DLSIKSolver
from src.core3d.ik.fabrik import FABRIKIKSolver

IK_SOLVERS: dict[str, type[BaseIKSolver]] = {
    "dls": DLSIKSolver,
    "fabrik": FABRIKIKSolver,
    "ccd": CCDIKSolver,
}

__all__ = [
    "BaseIKSolver",
    "CCDIKSolver",
    "DLSIKSolver",
    "FABRIKIKSolver",
    "IKConfig",
    "IK_SOLVERS",
]
