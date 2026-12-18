"""tests/test_settings_store.py — Tests de gestion securisee .env et config.yaml."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from src.api import AppSettingsUpdate, SettingsStore


def test_settings_store_env_secret_masking_and_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    env_path = tmp_path / ".env"
    env_path.write_text("# Local secrets\nOTHER_VAR=keep_me\n", encoding="utf-8")
    cfg_path = tmp_path / "config.yaml"

    store = SettingsStore(config_path=cfg_path, env_path=env_path)
    statuses = store.set_secrets(
        {
            "OPENAI_API_KEY": "sk-secret-value-1234",
            "GEMINI_API_KEY": "AIzaSecretKey9876",
        }
    )

    mode = env_path.stat().st_mode & 0o777
    assert mode == 0o600

    env_text = env_path.read_text(encoding="utf-8")
    assert "# Local secrets" in env_text
    assert "OTHER_VAR=keep_me" in env_text
    assert "OPENAI_API_KEY=sk-secret-value-1234" in env_text

    by_name = {s.name: s for s in statuses}
    assert by_name["OPENAI_API_KEY"].configured is True
    assert by_name["OPENAI_API_KEY"].masked_preview == "sk-...1234"
    assert by_name["GEMINI_API_KEY"].masked_preview == "AIz...9876"
    assert by_name["HF_TOKEN"].configured is False

    view_json = store.get_settings_view().model_dump_json()
    assert "sk-secret-value-1234" not in view_json
    assert "AIzaSecretKey9876" not in view_json

    # Suppression d'une cle via chaine vide
    store.set_secrets({"OPENAI_API_KEY": ""})
    assert os.environ.get("OPENAI_API_KEY") is None
    assert store.get_secret("OPENAI_API_KEY") is None

    with pytest.raises(ValueError):
        store.set_secrets({"AWS_SECRET_ACCESS_KEY": "forbidden"})


def test_settings_store_yaml_update_and_connection_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    env_path = tmp_path / ".env"
    cfg_path = tmp_path / "config.yaml"
    store = SettingsStore(config_path=cfg_path, env_path=env_path)

    # Mode offline rule_compiler par defaut
    offline_res = store.test_llm_connection()
    assert offline_res.ok is True
    assert offline_res.provider == "rule"

    cfg, view = store.update_settings(
        AppSettingsUpdate(
            intent_compiler="llm",
            llm_provider="openai",
            llm_model="gpt-4o",
            llm_base_url="https://mock.local/v1",
            ai_backend="mock",
            secrets={
                "OPENAI_API_KEY": "sk-test-token-9999",
                "GEMINI_API_KEY": "AIzaGeminiTest5678",
            },
        )
    )
    assert cfg.intent_compiler == "llm"
    assert cfg.llm_model == "gpt-4o"
    assert cfg.llm_base_url == "https://mock.local/v1"
    assert view.ai_backend == "mock"
    assert cfg_path.is_file()

    # Rechargement depuis disque dans une nouvelle instance
    reloaded = SettingsStore(config_path=cfg_path, env_path=env_path)
    assert reloaded.load_config().llm_model == "gpt-4o"

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        if "Authorization" in request.headers:
            assert request.headers["Authorization"] == "Bearer sk-test-token-9999"
            return httpx.Response(200, json={"data": []})
        if "x-goog-api-key" in request.headers:
            assert request.headers["x-goog-api-key"] == "AIzaGeminiTest5678"
            return httpx.Response(200, json={"name": "models/gemini-2.5-flash"})
        return httpx.Response(400)

    transport = httpx.MockTransport(_mock_handler)
    res_openai = reloaded.test_llm_connection(transport=transport)
    assert res_openai.ok is True
    assert res_openai.provider == "openai"

    res_gemini = reloaded.test_llm_connection(
        provider="gemini",
        model="gemini-2.5-flash",
        transport=transport,
    )
    assert res_gemini.ok is True
    assert res_gemini.provider == "gemini"
