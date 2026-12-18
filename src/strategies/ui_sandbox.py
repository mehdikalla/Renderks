"""src/strategies/ui_sandbox.py — Lancement du bac a sable physique 3D Viser."""

from __future__ import annotations

from src.schemas.config import AppConfig
from src.ui import PhysicsSandboxController, ViserPhysicsApp


def run_ui(config: AppConfig, template_id: str = "humanoid_anime") -> None:
    """Demarre le serveur Viser pour visualiser et manipuler la physique 3D."""
    controller = PhysicsSandboxController(
        template_id=template_id,
        solver_name=config.ik_solver,
    )
    app = ViserPhysicsApp(
        controller=controller,
        host=config.ui_host,
        port=config.ui_port,
    )
    app.run_forever()
