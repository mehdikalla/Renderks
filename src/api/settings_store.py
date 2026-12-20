"""src/api/settings_store.py — Gestion securisee des secrets (.env) et reglages (config.yaml)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.ai.intent.llm_compiler import LLMIntentCompiler
from src.schemas import (
    AIBackendType,
    AppConfig,
    CutoutModeType,
    IKSolverType,
    ImageFormatType,
    IntentCompilerType,
    LLMProviderType,
    SchedulerType,
    load_app_config,
)
from src.utils.io_utils import ensure_dir, read_yaml, write_yaml_atomic

SECRET_KEY_NAMES: tuple[str, ...] = ("OPENAI_API_KEY", "GEMINI_API_KEY", "HF_TOKEN")


def mask_secret(secret: str | None) -> str | None:
    """Masque une cle API en ne conservant au plus que prefixe et suffixe."""
    if secret is None:
        return None
    clean = secret.strip()
    if not clean:
        return None
    if len(clean) >= 10:
        return f"{clean[:3]}...{clean[-4:]}"
    return "****"


def _strip_quotes(raw_val: str) -> str:
    val = raw_val.strip()
    if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
        return val[1:-1]
    return val


def _format_env_line(key: str, value: str) -> str:
    single_line = value.replace("\r", "").replace("\n", "").strip()
    if any(ch in single_line for ch in (" ", "#", '"', "'")):
        escaped = single_line.replace('"', '\\"')
        return f'{key}="{escaped}"'
    return f"{key}={single_line}"


class SecretStatus(BaseModel):
    """Etat masque d'une cle API (sans jamais exposer le secret en clair)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    configured: bool
    masked_preview: str | None = None


class AppSettingsView(BaseModel):
    """Vue non-sensible des parametres applicatifs exposee a l'interface studio."""

    model_config = ConfigDict(extra="forbid")

    intent_compiler: IntentCompilerType
    llm_provider: LLMProviderType
    llm_model: str
    llm_base_url: str | None
    gemini_model: str
    api_timeout_s: float
    ai_backend: AIBackendType
    base_model_id: str
    vae_id: str | None
    clip_skip: int
    sdxl_scheduler: SchedulerType
    enable_face_detailer: bool
    hires_fix_enabled: bool
    hires_fix_scale: float
    hires_fix_denoise: float
    gemini_image_model: str
    fast_dev_run: bool
    cutout_mode: CutoutModeType
    render_width: int
    render_height: int
    num_inference_steps: int
    guidance_scale: float
    ik_solver: IKSolverType
    grounding_enabled: bool
    balance_enabled: bool
    collision_enabled: bool
    image_format: ImageFormatType
    canvas_width: int
    canvas_height: int
    pixels_per_meter: float
    secrets: list[SecretStatus] = Field(default_factory=list)


class AppSettingsUpdate(BaseModel):
    """Patch partiel des reglages studio et/ou des secrets .env."""

    model_config = ConfigDict(extra="forbid")

    intent_compiler: IntentCompilerType | None = None
    llm_provider: LLMProviderType | None = None
    llm_model: str | None = None
    llm_base_url: str | None = None
    gemini_model: str | None = None
    api_timeout_s: float | None = Field(default=None, gt=0.0)
    ai_backend: AIBackendType | None = None
    base_model_id: str | None = None
    vae_id: str | None = None
    clip_skip: int | None = Field(default=None, ge=1, le=4)
    sdxl_scheduler: SchedulerType | None = None
    enable_face_detailer: bool | None = None
    hires_fix_enabled: bool | None = None
    hires_fix_scale: float | None = Field(default=None, ge=1.0, le=2.0)
    hires_fix_denoise: float | None = Field(default=None, ge=0.05, le=0.85)
    gemini_image_model: str | None = None
    fast_dev_run: bool | None = None
    cutout_mode: CutoutModeType | None = None
    render_width: int | None = Field(default=None, ge=64)
    render_height: int | None = Field(default=None, ge=64)
    num_inference_steps: int | None = Field(default=None, ge=1)
    guidance_scale: float | None = Field(default=None, ge=0.0)
    ik_solver: IKSolverType | None = None
    grounding_enabled: bool | None = None
    balance_enabled: bool | None = None
    collision_enabled: bool | None = None
    image_format: ImageFormatType | None = None
    canvas_width: int | None = Field(default=None, ge=64)
    canvas_height: int | None = Field(default=None, ge=64)
    pixels_per_meter: float | None = Field(default=None, gt=0.0)
    secrets: dict[str, str | None] = Field(default_factory=dict)


class ConnectionTestResult(BaseModel):
    """Resultat d'un test de connectivite API externe."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    provider: str
    model: str
    detail: str


class SettingsStore:
    """Charge et persiste de maniere atomique config.yaml et les cles dans .env (0o600)."""

    _YAML_FIELDS: tuple[str, ...] = (
        "intent_compiler",
        "llm_provider",
        "llm_model",
        "llm_base_url",
        "gemini_model",
        "api_timeout_s",
        "ai_backend",
        "base_model_id",
        "vae_id",
        "clip_skip",
        "sdxl_scheduler",
        "enable_face_detailer",
        "hires_fix_enabled",
        "hires_fix_scale",
        "hires_fix_denoise",
        "gemini_image_model",
        "fast_dev_run",
        "cutout_mode",
        "render_width",
        "render_height",
        "num_inference_steps",
        "guidance_scale",
        "ik_solver",
        "grounding_enabled",
        "balance_enabled",
        "collision_enabled",
        "image_format",
        "canvas_width",
        "canvas_height",
        "pixels_per_meter",
    )

    def __init__(
        self,
        config_path: Path = Path("config.yaml"),
        env_path: Path = Path(".env"),
    ) -> None:
        self.config_path = config_path
        self.env_path = env_path

    def _parse_env_file(self) -> dict[str, str]:
        if not self.env_path.is_file():
            return {}
        parsed: dict[str, str] = {}
        for raw_line in self.env_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[7:].strip()
            if "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            clean_key = key.strip()
            if clean_key in SECRET_KEY_NAMES:
                parsed[clean_key] = _strip_quotes(val)
        return parsed

    def load_env(self, override: bool = False) -> dict[str, str]:
        """Charge les cles autorisees de .env vers os.environ et les retourne."""
        parsed = self._parse_env_file()
        for key, value in parsed.items():
            if not value:
                continue
            if override or key not in os.environ or not os.environ.get(key):
                os.environ[key] = value
        return parsed

    def get_secret(self, key: str) -> str | None:
        """Retourne un secret depuis os.environ ou en repli depuis .env."""
        if key not in SECRET_KEY_NAMES:
            return None
        env_val = os.environ.get(key)
        if env_val is not None and env_val.strip():
            return env_val.strip()
        file_val = self._parse_env_file().get(key)
        if file_val is not None and file_val.strip():
            return file_val.strip()
        return None

    def set_secrets(self, updates: dict[str, str | None]) -> list[SecretStatus]:
        """Met a jour atomiquement .env (permissions 0o600) et os.environ."""
        for key in updates:
            if key not in SECRET_KEY_NAMES:
                raise ValueError(
                    f"Cle secrete non autorisee : '{key}'. Cles valides : {SECRET_KEY_NAMES}."
                )

        existing_lines = (
            self.env_path.read_text(encoding="utf-8").splitlines()
            if self.env_path.is_file()
            else []
        )

        clean_updates: dict[str, str | None] = {}
        for key, val in updates.items():
            if val is None or not val.strip():
                clean_updates[key] = None
            else:
                clean_updates[key] = val.replace("\r", "").replace("\n", "").strip()

        new_lines: list[str] = []
        handled_keys: set[str] = set()

        for line in existing_lines:
            stripped = line.strip()
            line_key: str | None = None
            if stripped and not stripped.startswith("#"):
                candidate = stripped[7:].strip() if stripped.startswith("export ") else stripped
                if "=" in candidate:
                    line_key = candidate.split("=", 1)[0].strip()

            if line_key is not None and line_key in clean_updates:
                handled_keys.add(line_key)
                target_val = clean_updates[line_key]
                if target_val is not None:
                    new_lines.append(_format_env_line(line_key, target_val))
                continue
            new_lines.append(line)

        for key, target_val in clean_updates.items():
            if key not in handled_keys and target_val is not None:
                new_lines.append(_format_env_line(key, target_val))

        content = "\n".join(new_lines) + ("\n" if new_lines else "")
        self._write_env_atomic(content)

        for key, target_val in clean_updates.items():
            if target_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = target_val

        return self.get_secret_statuses()

    def _write_env_atomic(self, content: str) -> None:
        ensure_dir(self.env_path.parent)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_env_", dir=str(self.env_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
                tmp_file.write(content)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, self.env_path)
            os.chmod(self.env_path, 0o600)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def get_secret_statuses(self) -> list[SecretStatus]:
        """Retourne l'etat masque des cles configurees sans jamais divulguer le secret."""
        statuses: list[SecretStatus] = []
        for name in SECRET_KEY_NAMES:
            val = self.get_secret(name)
            statuses.append(
                SecretStatus(
                    name=name,
                    configured=val is not None,
                    masked_preview=mask_secret(val),
                )
            )
        return statuses

    def load_config(self) -> AppConfig:
        """Charge AppConfig depuis config.yaml (ou defauts Pydantic si absent)."""
        return load_app_config(self.config_path if self.config_path.is_file() else None)

    def get_settings_view(self, config_override: AppConfig | None = None) -> AppSettingsView:
        """Construit la vue non-sensible des parametres et statuts de secrets."""
        cfg = config_override or self.load_config()
        return AppSettingsView(
            intent_compiler=cfg.intent_compiler,
            llm_provider=cfg.llm_provider,
            llm_model=cfg.llm_model,
            llm_base_url=cfg.llm_base_url,
            gemini_model=cfg.gemini_model,
            api_timeout_s=cfg.api_timeout_s,
            ai_backend=cfg.ai_backend,
            base_model_id=cfg.base_model_id,
            vae_id=cfg.vae_id,
            clip_skip=cfg.clip_skip,
            sdxl_scheduler=cfg.sdxl_scheduler,
            enable_face_detailer=cfg.enable_face_detailer,
            hires_fix_enabled=cfg.hires_fix_enabled,
            hires_fix_scale=cfg.hires_fix_scale,
            hires_fix_denoise=cfg.hires_fix_denoise,
            gemini_image_model=cfg.gemini_image_model,
            fast_dev_run=cfg.fast_dev_run,
            cutout_mode=cfg.cutout_mode,
            render_width=cfg.render_width,
            render_height=cfg.render_height,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            ik_solver=cfg.ik_solver,
            grounding_enabled=cfg.grounding_enabled,
            balance_enabled=cfg.balance_enabled,
            collision_enabled=cfg.collision_enabled,
            image_format=cfg.image_format,
            canvas_width=cfg.canvas_width,
            canvas_height=cfg.canvas_height,
            pixels_per_meter=cfg.pixels_per_meter,
            secrets=self.get_secret_statuses(),
        )

    def update_settings(self, patch: AppSettingsUpdate) -> tuple[AppConfig, AppSettingsView]:
        """Met a jour config.yaml (valide par AppConfig) et les cles dans .env."""
        if patch.secrets:
            self.set_secrets(patch.secrets)

        raw_yaml: dict[str, Any] = read_yaml(self.config_path) if self.config_path.is_file() else {}
        for field_name in self._YAML_FIELDS:
            val = getattr(patch, field_name)
            if val is not None:
                raw_yaml[field_name] = val
            elif (
                field_name in ("llm_base_url", "vae_id")
                and field_name in patch.model_fields_set
            ):
                raw_yaml[field_name] = None

        AppConfig.model_validate(raw_yaml)
        write_yaml_atomic(self.config_path, raw_yaml)
        new_cfg = self.load_config()
        return new_cfg, self.get_settings_view(new_cfg)

    def test_llm_connection(
        self,
        provider: LLMProviderType | None = None,
        model: str | None = None,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> ConnectionTestResult:
        """Teste la connectivite du compilateur d'intention configure."""
        cfg = self.load_config()
        if cfg.intent_compiler == "rule" and provider is None:
            return ConnectionTestResult(
                ok=True,
                provider="rule",
                model="offline",
                detail="Mode rule_compiler offline actif (aucune API requise).",
            )

        active_provider: LLMProviderType = provider or cfg.llm_provider
        active_model = model or (cfg.gemini_model if active_provider == "gemini" else cfg.llm_model)
        active_base_url = base_url if base_url is not None else cfg.llm_base_url
        env_var = "GEMINI_API_KEY" if active_provider == "gemini" else "OPENAI_API_KEY"
        secret = self.get_secret(env_var)

        ok, detail = LLMIntentCompiler.test_connection(
            provider=active_provider,
            model=active_model,
            api_key=secret,
            base_url=active_base_url,
            timeout_s=cfg.api_timeout_s,
            transport=transport,
        )
        return ConnectionTestResult(
            ok=ok,
            provider=active_provider,
            model=active_model,
            detail=detail,
        )
