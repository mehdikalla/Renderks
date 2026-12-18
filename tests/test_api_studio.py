"""tests/test_api_studio.py — Tests FastAPI REST, arborescence fichiers, chat et WebSocket 3D."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.schemas import AppConfig


def _find_node(node: dict[str, Any], name: str) -> dict[str, Any] | None:
    if node.get("name") == name:
        return node
    for child in node.get("children", []):
        found = _find_node(child, name)
        if found is not None:
            return found
    return None


def _collect_nodes(node: dict[str, Any], predicate: Any) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if predicate(node):
        hits.append(node)
    for child in node.get("children", []):
        hits.extend(_collect_nodes(child, predicate))
    return hits


def test_api_has_zero_torch_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers", raising=False)
    monkeypatch.delitem(sys.modules, "transformers", raising=False)

    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
    )
    app = create_app(
        config=cfg,
        config_path=tmp_path / "config.yaml",
        env_path=tmp_path / ".env",
    )
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules
    assert "transformers" not in sys.modules


def test_api_settings_and_llm_connection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    env_path = tmp_path / ".env"
    cfg_path = tmp_path / "config.yaml"
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
    )
    app = create_app(config=cfg, config_path=cfg_path, env_path=env_path)
    client = TestClient(app)

    init_res = client.get("/api/settings")
    assert init_res.status_code == 200
    init_body = init_res.json()
    assert all(not sec["configured"] for sec in init_body["secrets"])

    put_res = client.put(
        "/api/settings",
        json={
            "intent_compiler": "rule",
            "ai_backend": "mock",
            "secrets": {"OPENAI_API_KEY": "sk-api-secret-8888"},
        },
    )
    assert put_res.status_code == 200
    put_body = put_res.json()
    assert "sk-api-secret-8888" not in put_res.text
    sec_map = {s["name"]: s for s in put_body["secrets"]}
    assert sec_map["OPENAI_API_KEY"]["configured"] is True
    assert sec_map["OPENAI_API_KEY"]["masked_preview"] == "sk-...8888"
    assert (env_path.stat().st_mode & 0o777) == 0o600
    assert cfg_path.is_file()

    llm_res = client.post("/api/settings/test-llm", json={})
    assert llm_res.status_code == 200
    llm_body = llm_res.json()
    assert llm_body["ok"] is True
    assert llm_body["provider"] == "rule"


def test_api_projects_tree_entities_scenes_and_render_flow(tmp_path: Path) -> None:
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
    )
    app = create_app(
        config=cfg,
        config_path=tmp_path / "config.yaml",
        env_path=tmp_path / ".env",
    )
    client = TestClient(app)

    # 1. Creation projet & detection conflit 409
    create_res = client.post(
        "/api/projects",
        json={
            "project_id": "studio_web",
            "name": "Studio Web",
            "positive_prompt": "clean anime cel shading",
        },
    )
    assert create_res.status_code == 200
    assert create_res.json()["project_id"] == "studio_web"

    dup_res = client.post(
        "/api/projects",
        json={"project_id": "studio_web", "name": "Duplicate"},
    )
    assert dup_res.status_code == 409

    list_res = client.get("/api/projects")
    assert list_res.status_code == 200
    summaries = list_res.json()
    assert len(summaries) == 1
    assert summaries[0]["active"] is True

    # 2. Concept generation, validation & chargement dans viewport
    concept_res = client.post(
        "/api/projects/studio_web/entities/concept",
        json={
            "entity_id": "char_alice",
            "display_name": "Alice",
            "category": "character",
            "prompt": "detective girl, navy hair",
            "num_variations": 3,
            "ai_backend": "mock",
            "fast_dev_run": True,
        },
    )
    assert concept_res.status_code == 200
    concept_body = concept_res.json()
    assert len(concept_body["candidates"]) == 3
    assert concept_body["grid_data_url"].startswith("data:image/png;base64,")

    val_res = client.post(
        "/api/projects/studio_web/entities/char_alice/validate",
        json={"variation_id": "var_02"},
    )
    assert val_res.status_code == 200
    val_body = val_res.json()
    assert val_body["entity"]["status"] == "validated"
    assert val_body["face_preview_data_url"].startswith("data:image/png;base64,")

    load_ent_res = client.post("/api/projects/studio_web/entities/char_alice/load")
    assert load_ent_res.status_code == 200
    assert load_ent_res.json()["active_entity_id"] == "char_alice"
    assert len(load_ent_res.json()["meshes"]) >= 1

    # 3. Verification arborescence & sauvegarde scene
    tree_res = client.get("/api/projects/studio_web/tree")
    assert tree_res.status_code == 200
    tree = tree_res.json()
    alice_dir = _find_node(tree, "Alice (char_alice)")
    assert alice_dir is not None
    assert _find_node(alice_dir, "concept_panel") is not None
    assert _find_node(alice_dir, "canonical_refs") is not None

    save_scene_res = client.post(
        "/api/projects/studio_web/scenes",
        json={"scene_id": "alice_bust", "image_tag": "alice bust", "framing": "bust"},
    )
    assert save_scene_res.status_code == 200

    # 4. Passes live ModernGL & rendu + export Ren'Py
    passes_res = client.post(
        "/api/viewport/passes-preview",
        json={"framing": "bust", "resolution": [128, 128]},
    )
    assert passes_res.status_code == 200
    passes_body = passes_res.json()
    assert len(passes_body["passes_present"]) == 6
    assert passes_body["sheet_data_url"].startswith("data:image/png;base64,")

    render_res = client.post(
        "/api/projects/studio_web/render",
        json={
            "scene_id": "alice_bust",
            "image_tag": "alice bust",
            "framing": "bust",
            "ai_backend": "mock",
            "fast_dev_run": True,
        },
    )
    assert render_res.status_code == 200
    render_body = render_res.json()
    assert render_body["preview_data_url"].startswith("data:image/png;base64,")
    assert 'image alice bust = "images/characters/alice_bust.webp"' in render_body["rpy_text"]

    # 5. Exports visibles dans l'arbre + lecture binaire/texte + blocage path traversal
    tree_after = client.get("/api/projects/studio_web/tree").json()
    exports_folder = _find_node(tree_after, "Exports Ren'Py")
    assert exports_folder is not None
    sprites = _collect_nodes(exports_folder, lambda n: n.get("kind") == "export_sprite")
    rpys = _collect_nodes(exports_folder, lambda n: n.get("kind") == "rpy_script")
    assert len(sprites) >= 1
    assert len(rpys) >= 1

    sprite_rel = sprites[0]["rel_path"]
    images_rpy = next(r for r in rpys if "images" in r["name"])
    rpy_rel = images_rpy["rel_path"]
    assert client.get(f"/api/projects/studio_web/files?path={sprite_rel}").status_code == 200
    rpy_dl = client.get(f"/api/projects/studio_web/files/text?path={rpy_rel}")
    assert rpy_dl.status_code == 200
    assert "alice bust" in rpy_dl.text

    traversal = client.get("/api/projects/studio_web/files?path=../../etc/passwd")
    assert traversal.status_code == 400

    # 6. Changement de style -> dirty tracking -> batch re-render
    style_res = client.put(
        "/api/projects/studio_web/style",
        json={"positive_prompt": "watercolor anime style, soft ink"},
    )
    assert style_res.status_code == 200
    assert style_res.json()["global_style"]["style_version"] == 2
    assert client.get("/api/projects").json()[0]["dirty_scene_ids"] == ["alice_bust"]

    batch_res = client.post(
        "/api/projects/studio_web/batch",
        json={"ai_backend": "mock", "fast_dev_run": True},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["rendered_scene_ids"] == ["alice_bust"]
    assert client.get("/api/projects").json()[0]["dirty_scene_ids"] == []

    # 7. Nettoyage CRUD
    assert client.delete("/api/projects/studio_web/scenes/alice_bust").status_code == 200
    assert client.delete("/api/projects/studio_web/entities/char_alice").status_code == 200
    assert client.delete("/api/projects/studio_web").status_code == 200
    assert client.get("/api/projects").json() == []


def test_api_chat_and_websocket_viewport_sync(tmp_path: Path) -> None:
    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
    )
    app = create_app(
        config=cfg,
        config_path=tmp_path / "config.yaml",
        env_path=tmp_path / ".env",
    )
    client = TestClient(app)

    with client.websocket_connect("/ws/viewport") as ws:
        msg0 = ws.receive_json()
        assert msg0["type"] == "state"
        vp0 = msg0["data"]
        assert len(vp0["meshes"]) >= 1
        assert len(vp0["meshes"][0]["vertices"]) % 3 == 0
        assert len(vp0["effectors"]) >= 1

        ws.send_json(
            {
                "action": "set_effector",
                "payload": {
                    "key": "hand_r",
                    "enabled": True,
                    "target_position": [-0.20, 1.35, 0.25],
                },
            }
        )
        msg1 = ws.receive_json()
        assert msg1["type"] == "state"
        eff_map1 = {e["key"]: e for e in msg1["data"]["effectors"]}
        assert eff_map1["hand_r"]["enabled"] is True

        chat_res = client.post("/api/chat", json={"prompt": "Gros plan, sourire, salue"})
        assert chat_res.status_code == 200
        chat_body = chat_res.json()
        assert chat_body["active_framing"] == "closeup"
        assert len(chat_body["batch"]["commands"]) >= 2

        msg2 = ws.receive_json()
        assert msg2["type"] == "state"
        assert msg2["data"]["camera"]["framing_preset"] == "closeup"

        history = client.get("/api/chat/history").json()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

        ws.send_json({"action": "undo", "payload": {}})
        msg3 = ws.receive_json()
        assert msg3["type"] == "state"

    clear_res = client.delete("/api/chat/history")
    assert clear_res.status_code == 200
    assert client.get("/api/chat/history").json() == []


def test_api_serves_compiled_frontend_spa_if_present(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<!doctype html><html><body><div id='root'>Renderks</div></body></html>",
        encoding="utf-8",
    )
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
    )
    app = create_app(
        config=cfg,
        config_path=tmp_path / "config.yaml",
        env_path=tmp_path / ".env",
        frontend_dist_dir=dist_dir,
    )
    client = TestClient(app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "Renderks" in root_res.text

    spa_res = client.get("/studio/char_alice")
    assert spa_res.status_code == 200
    assert "Renderks" in spa_res.text

    asset_res = client.get("/assets/app.js")
    assert asset_res.status_code == 200
    assert "console.log('ok')" in asset_res.text

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "ok"}

    missing_api = client.get("/api/nonexistent_route")
    assert missing_api.status_code == 404


def test_cli_ui_engine_option_and_web_strategy_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn
    from fastapi import FastAPI

    from main import build_parser
    from src.strategies.ui_sandbox import run_ui

    parser = build_parser()
    assert parser.parse_args(["--mode", "ui"]).ui_engine == "web"
    assert parser.parse_args(["--mode", "ui", "--ui_engine", "viser"]).ui_engine == "viser"

    captured: dict[str, Any] = {}

    def _fake_run(app: Any, host: str, port: int, log_level: str = "info") -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port
        captured["log_level"] = log_level

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    cfg = AppConfig(
        projects_dir=str(tmp_path / "projects"),
        runs_dir=str(tmp_path / "runs"),
        fast_dev_run=True,
        ai_backend="mock",
        ui_host="127.0.0.1",
        ui_port=8123,
    )
    run_ui(config=cfg, template_id="humanoid_anime", ui_engine="web")

    assert isinstance(captured["app"], FastAPI)
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert "torch" not in sys.modules
