"""src/strategies/ui_sandbox.py — Lancement du studio interactif (Web FastAPI/Three.js ou Viser)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from src.schemas.config import AppConfig
from src.utils.logging_utils import log_info, log_warning


def run_ui(
    config: AppConfig,
    template_id: str = "humanoid_anime",
    ui_engine: Literal["web", "viser"] = "web",
) -> None:
    """Demarre le studio web unifie (FastAPI + React/Three.js) ou le viewer Viser."""
    if ui_engine == "web":
        import uvicorn

        from src.api import create_app

        frontend_dist = Path("frontend/dist")
        if not (frontend_dist / "index.html").is_file():
            log_warning(
                "Build frontend absent ('frontend/dist/index.html'). Compilez-le avec : "
                "npm --prefix frontend install && npm --prefix frontend run build"
            )

        app = create_app(
            config=config,
            frontend_dist_dir=frontend_dist,
            initial_template=template_id,
        )
        log_info(
            f"Renderks Studio Web actif sur http://localhost:{config.ui_port} "
            f"(bind {config.ui_host}:{config.ui_port})."
        )
        log_info(
            "Si execute sur Vast.ai, ouvrir un tunnel SSH : "
            f"ssh -p <PORT> -L {config.ui_port}:localhost:{config.ui_port} root@<IP>"
        )
        uvicorn.run(app, host=config.ui_host, port=config.ui_port, log_level="info")
        return

    from src.ui import PhysicsSandboxController, ViserPhysicsApp, WorkspaceBridge

    controller = PhysicsSandboxController(
        template_id=template_id,
        solver_name=config.ik_solver,
    )
    bridge = WorkspaceBridge(config=config, controller=controller)
    viser_app = ViserPhysicsApp(
        controller=controller,
        host=config.ui_host,
        port=config.ui_port,
        bridge=bridge,
    )
    viser_app.run_forever()
