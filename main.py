"""main.py — Point d'entree CLI unifie de Renderks (configuration YAML + strategies)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.schemas.config import AppConfig, load_app_config
from src.strategies import STRATEGIES
from src.utils.logging_utils import log_error, log_info
from src.utils.seed import set_seed

_UNIMPLEMENTED_MILESTONES: dict[str, str] = {
    "concept": "Jalon 4 (pipeline IA de variations et validation d'entite)",
    "pose": "Jalon 2/5 (solveur IK, heuristiques et manipulation de scene)",
    "batch": "Jalon 4 (re-rendu batch des scenes obsoletes)",
}


def build_parser() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments en ligne de commande."""
    parser = argparse.ArgumentParser(
        description="Renderks — Pipeline 3D deterministe -> Rendu IA -> Export 2D Ren'Py"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Chemin vers le fichier YAML de configuration (defaut : config.yaml si present)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["init", "status", "concept", "pose", "render", "batch", "ui"],
        help="Etape ou workflow a executer",
    )
    parser.add_argument("--project", type=str, default=None, help="Identifiant (slug) du projet")
    parser.add_argument("--scene", type=str, default=None, help="Identifiant (slug) de la scene")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Nom complet du projet (--mode init)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Prompt de style global ou d'entite",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="Prompt negatif du style global",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Autorise l'ecrasement d'un projet existant lors de l'initialisation",
    )
    parser.add_argument(
        "--template",
        type=str,
        default="humanoid_anime",
        choices=[
            "humanoid_anime",
            "humanoid_realistic",
            "prop_articulated",
            "prop_rigid",
            "decor_stage",
        ],
        help="Template de rig charge par defaut en mode --ui",
    )

    # Surcharges explicites de config.yaml (n'ecrasent que si fournies en CLI)
    parser.add_argument("--projects_dir", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--runs_dir", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--fast_dev_run", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--profiler", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument(
        "--ai_backend",
        type=str,
        choices=["diffusers_sdxl", "mock"],
        default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--intent_compiler",
        type=str,
        choices=["rule", "llm"],
        default=argparse.SUPPRESS,
    )
    parser.add_argument("--ui_host", type=str, default=argparse.SUPPRESS)
    parser.add_argument("--ui_port", type=int, default=argparse.SUPPRESS)
    return parser


def _resolve_config(args: argparse.Namespace) -> AppConfig:
    yaml_path: Path | None
    if args.config is not None:
        candidate = Path(args.config)
        if not candidate.is_file():
            raise FileNotFoundError(f"Fichier de configuration introuvable : '{candidate}'.")
        yaml_path = candidate
    else:
        default_yaml = Path("config.yaml")
        yaml_path = default_yaml if default_yaml.is_file() else None

    override_keys = {
        "projects_dir",
        "runs_dir",
        "seed",
        "fast_dev_run",
        "device",
        "profiler",
        "ai_backend",
        "intent_compiler",
        "ui_host",
        "ui_port",
    }
    args_dict = vars(args)
    cli_overrides: dict[str, Any] = {
        key: args_dict[key] for key in override_keys if key in args_dict
    }
    return load_app_config(yaml_path=yaml_path, cli_overrides=cli_overrides)


def main(argv: list[str] | None = None) -> int:
    """Point d'entree principal de la CLI Renderks."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = _resolve_config(args)
    except (FileNotFoundError, ValueError) as exc:
        log_error(str(exc))
        return 1

    # Les modes deterministes hors GPU n'importent jamais PyTorch
    set_seed(config.seed, include_torch=False)
    log_info(
        f"Lancement Renderks | mode={args.mode} | ai_backend={config.ai_backend} | "
        f"seed={config.seed}"
    )

    project_id: str | None = args.project or config.active_project

    if args.mode == "init":
        if not project_id:
            log_error("L'argument --project est requis pour le mode 'init'.")
            return 1
        STRATEGIES["init"](
            config=config,
            project_id=project_id,
            name=args.name,
            positive_prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            overwrite=args.overwrite,
        )
        return 0

    if args.mode == "status":
        if not project_id:
            log_error("L'argument --project (ou active_project) est requis pour le mode 'status'.")
            return 1
        STRATEGIES["status"](config=config, project_id=project_id)
        return 0

    if args.mode == "render":
        if not project_id or not args.scene:
            log_error("Les arguments --project et --scene sont requis pour le mode 'render'.")
            return 1
        try:
            STRATEGIES["render"](config=config, project_id=project_id, scene_id=args.scene)
        except (FileNotFoundError, NotImplementedError, ValueError) as exc:
            log_error(str(exc))
            return 1
        return 0

    if args.mode == "ui":
        STRATEGIES["ui"](config=config, template_id=args.template)
        return 0

    milestone = _UNIMPLEMENTED_MILESTONES.get(args.mode, "un jalon ulterieur")
    log_error(f"Le mode '{args.mode}' sera implemente dans {milestone}.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
