"""src/strategies/ui_sandbox.py — Lancement du studio interactif 3D Viser."""

from __future__ import annotations

from src.schemas.config import AppConfig


def run_ui(config: AppConfig, template_id: str = "humanoid_anime") -> None:
    """Demarre le serveur Viser connecte au WorkspaceBridge du projet."""
    from src.ui import PhysicsSandboxController, ViserPhysicsApp, WorkspaceBridge

    controller = PhysicsSandboxController(
        template_id=template_id,
        solver_name=config.ik_solver,
    )
    bridge = WorkspaceBridge(config=config, controller=controller)
    app = ViserPhysicsApp(
        controller=controller,
        host=config.ui_host,
        port=config.ui_port,
        bridge=bridge,
    )
    app.run_forever()
