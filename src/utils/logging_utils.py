"""src/utils/logging_utils.py — Journalisation standardisee alignee sur U-P3MG."""

from __future__ import annotations

from pathlib import Path


def _emit(prefix: str, message: str, log_file: Path | None = None) -> None:
    line = f"{prefix} {message}"
    print(line)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def log_info(message: str, log_file: Path | None = None) -> None:
    """Affiche et journalise un message d'information."""
    _emit("[INFO]", message, log_file=log_file)


def log_warning(message: str, log_file: Path | None = None) -> None:
    """Affiche et journalise un avertissement."""
    _emit("[AVERTISSEMENT]", message, log_file=log_file)


def log_error(message: str, log_file: Path | None = None) -> None:
    """Affiche et journalise une erreur."""
    _emit("[ERREUR]", message, log_file=log_file)
