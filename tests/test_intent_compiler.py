"""tests/test_intent_compiler.py — Tests du compilateur d'intentions 3D (rule & LLM)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

from main import main
from src.ai.intent import (
    INTENT_COMPILERS,
    LLMIntentCompiler,
    RuleIntentCompiler,
    build_intent_context,
    compile_intent,
    validate_and_sanitize_batch,
)
from src.core3d import KinematicGraph, build_rig
from src.project import ProjectManager, SceneStore
from src.schemas import (
    AppConfig,
    KinematicCommand,
    KinematicCommandBatch,
    MorphologicalParams,
)
from src.ui import PhysicsSandboxController


def test_intent_module_has_zero_torch_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delitem(sys.modules, "diffusers", raising=False)
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    assert "rule" in INTENT_COMPILERS
    assert "llm" in INTENT_COMPILERS
    assert "torch" not in sys.modules
    assert "diffusers" not in sys.modules
    assert "transformers" not in sys.modules


def test_rule_compiler_french_and_english_multi_intent() -> None:
    graph = KinematicGraph(build_rig("humanoid_anime", "alice", MorphologicalParams()))
    ctx = build_intent_context(graph, instance_id="alice_0", height_m=1.68, active_framing="bust")
    compiler = RuleIntentCompiler()

    prompt_fr = "Gros plan, sourire, salue, regarde a droite, tiens une lanterne"
    batch_1 = compiler.compile(prompt_fr, ctx)
    batch_2 = compiler.compile(prompt_fr, ctx)
    assert batch_1 == batch_2
    assert batch_1.source == "rule_compiler"

    actions = {cmd.action: cmd for cmd in batch_1.commands}
    assert actions["set_framing"].framing_preset == "closeup"
    assert actions["apply_pose_preset"].preset_name == "wave_right"
    assert actions["set_look_at"].node_id == "head"
    assert actions["set_look_at"].target_position is not None
    assert actions["set_look_at"].target_position[0] < 0.0
    assert actions["set_expression"].expression_tag == "happy"
    assert actions["attach_socket"].socket_id == "hand_r_grip"

    prompt_en = (
        "Full body view, hands on hips, serious expression, look forward, hold prop in left hand"
    )
    batch_en = compiler.compile(prompt_en, ctx)
    actions_en = {cmd.action: cmd for cmd in batch_en.commands}
    assert actions_en["set_framing"].framing_preset == "full_body"
    assert actions_en["apply_pose_preset"].preset_name == "hands_on_hips"
    assert actions_en["set_expression"].expression_tag == "serious"
    assert actions_en["attach_socket"].socket_id == "hand_l_grip"
    assert actions_en["set_look_at"].target_position is not None
    assert actions_en["set_look_at"].target_position[2] > 1.0


def test_validate_and_sanitize_batch_rejects_invalid_nodes_and_nan() -> None:
    graph = KinematicGraph(build_rig("humanoid_anime", "alice"))
    batch = KinematicCommandBatch(
        source="llm_compiler",
        raw_prompt="test validation",
        commands=[
            KinematicCommand(
                action="set_ik_target",
                instance_id="alice_0",
                node_id="non_existent_bone",
                target_position=(0.1, 1.2, 0.2),
            ),
            KinematicCommand(
                action="set_ik_target",
                instance_id="alice_0",
                node_id="hand_r",
                target_position=(float("nan"), 1.2, 0.2),
            ),
            KinematicCommand(
                action="set_ik_target",
                instance_id="alice_0",
                node_id="hand_r",
                target_position=(25.0, 1.2, 0.2),
            ),
            KinematicCommand(
                action="attach_socket",
                instance_id="alice_0",
                socket_id="unknown_socket",
            ),
            KinematicCommand(
                action="apply_pose_preset",
                instance_id="alice_0",
                preset_name="backflip_extreme",
            ),
            KinematicCommand(
                action="set_fk_rotation",
                instance_id="alice_0",
                node_id="spine_lower",
                target_rotation_xyzw=(0.0, 0.0, 0.0, 2.0),
            ),
            KinematicCommand(
                action="set_ik_target",
                instance_id="alice_0",
                node_id="hand_r",
                target_position=(-0.2, 1.4, 0.2),
                pole_vector=(float("inf"), 1.0, 0.0),
            ),
        ],
    )

    sanitized, warnings = validate_and_sanitize_batch(batch, graph)
    assert len(warnings) == 6
    assert len(sanitized.commands) == 2

    fk_cmd = sanitized.commands[0]
    assert fk_cmd.action == "set_fk_rotation"
    assert fk_cmd.target_rotation_xyzw == pytest.approx((0.0, 0.0, 0.0, 1.0))

    ik_cmd = sanitized.commands[1]
    assert ik_cmd.action == "set_ik_target"
    assert ik_cmd.pole_vector is None


def test_llm_compiler_openai_and_gemini_with_mock_transport() -> None:
    graph = KinematicGraph(build_rig("humanoid_anime", "alice"))
    ctx = build_intent_context(graph, instance_id="alice_0")

    captured_openai: list[httpx.Request] = []

    def _openai_handler(request: httpx.Request) -> httpx.Response:
        captured_openai.append(request)
        if request.method == "GET" and request.url.path.endswith("/models"):
            if request.headers.get("Authorization") == "Bearer sk-valid-test-key":
                return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
            return httpx.Response(401, json={"error": "unauthorized"})

        payload = {
            "choices": [
                {
                    "message": {
                        "content": (
                            "```json\n"
                            + json.dumps(
                                {
                                    "commands": [
                                        {
                                            "action": "apply_pose_preset",
                                            "instance_id": "alice_0",
                                            "preset_name": "wave_right",
                                        },
                                        {
                                            "action": "set_framing",
                                            "instance_id": "alice_0",
                                            "framing_preset": "closeup",
                                        },
                                    ]
                                }
                            )
                            + "\n```"
                        )
                    }
                }
            ]
        }
        return httpx.Response(200, json=payload)

    openai_transport = httpx.MockTransport(_openai_handler)
    cfg_openai = AppConfig(
        intent_compiler="llm",
        llm_provider="openai",
        llm_model="gpt-4o-mini",
        llm_base_url="https://custom.llm.local/v1",
    )
    batch_openai = compile_intent(
        "Fais un signe en gros plan",
        ctx,
        cfg_openai,
        api_key="sk-valid-test-key",
        transport=openai_transport,
    )
    assert batch_openai.source == "llm_compiler"
    assert len(batch_openai.commands) == 2
    assert captured_openai[-1].url.path == "/v1/chat/completions"
    assert captured_openai[-1].headers.get("Authorization") == "Bearer sk-valid-test-key"

    ok, msg = LLMIntentCompiler.test_connection(
        provider="openai",
        model="gpt-4o-mini",
        api_key="sk-valid-test-key",
        base_url="https://custom.llm.local/v1",
        transport=openai_transport,
    )
    assert ok is True
    assert "200" in msg

    bad_secret = "sk-do-not-leak-me"
    bad_ok, bad_msg = LLMIntentCompiler.test_connection(
        provider="openai",
        model="gpt-4o-mini",
        api_key=bad_secret,
        base_url="https://custom.llm.local/v1",
        transport=openai_transport,
    )
    assert bad_ok is False
    assert "401" in bad_msg
    assert bad_secret not in bad_msg

    # Test Gemini provider
    captured_gemini: list[httpx.Request] = []

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        captured_gemini.append(request)
        assert request.headers.get("x-goog-api-key") == "gemini-secret-xyz"
        if request.method == "GET":
            return httpx.Response(200, json={"name": "models/gemini-2.5-flash"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "commands": [
                                                {
                                                    "action": "set_expression",
                                                    "instance_id": "alice_0",
                                                    "expression_tag": "happy",
                                                }
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    gemini_transport = httpx.MockTransport(_gemini_handler)
    cfg_gemini = AppConfig(
        intent_compiler="llm",
        llm_provider="gemini",
        gemini_model="gemini-2.5-flash",
    )
    batch_gemini = compile_intent(
        "Souris",
        ctx,
        cfg_gemini,
        api_key="gemini-secret-xyz",
        transport=gemini_transport,
    )
    assert batch_gemini.source == "llm_compiler"
    assert batch_gemini.commands[0].expression_tag == "happy"
    assert captured_gemini[0].url.path.endswith("/models/gemini-2.5-flash:generateContent")

    gem_ok, _ = LLMIntentCompiler.test_connection(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key="gemini-secret-xyz",
        transport=gemini_transport,
    )
    assert gem_ok is True


def test_llm_compiler_fallback_to_rule_and_strict_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    graph = KinematicGraph(build_rig("humanoid_anime", "alice"))
    ctx = build_intent_context(graph, instance_id="alice_0")

    strict_compiler = LLMIntentCompiler(provider="openai", fallback_to_rule=False)
    with pytest.raises(RuntimeError):
        strict_compiler.compile("Salue", ctx)

    fallback_compiler = LLMIntentCompiler(provider="openai", fallback_to_rule=True)
    fallback_batch = fallback_compiler.compile("Salue", ctx)
    assert fallback_batch.source == "rule_compiler"
    assert any(cmd.action == "apply_pose_preset" for cmd in fallback_batch.commands)

    bad_json_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})
    )
    bad_json_fallback = LLMIntentCompiler(
        provider="openai",
        api_key="sk-fake-123",
        fallback_to_rule=True,
        transport=bad_json_transport,
    )
    recovered = bad_json_fallback.compile("Gros plan", ctx)
    assert recovered.source == "rule_compiler"
    assert recovered.commands[0].framing_preset == "closeup"


def test_apply_command_batch_to_controller_and_cli_pose_prompt(tmp_path: Path) -> None:
    ctrl = PhysicsSandboxController(template_id="humanoid_anime")
    ctx = build_intent_context(ctrl.graph, instance_id="sandbox_0")
    batch = RuleIntentCompiler().compile("Salue, tiens une lanterne", ctx)

    undo_before = len(ctrl._undo_stack)
    snap, warnings = ctrl.apply_command_batch(batch)
    assert warnings == []
    assert len(ctrl._undo_stack) == undo_before + 1
    assert ctrl.effectors["hand_r"].enabled is True
    assert ctrl.attach_prop_enabled is True
    assert len(snap.attached_prop_meshes) >= 1

    ctrl.undo()
    assert ctrl.effectors["hand_r"].enabled is False
    assert ctrl.attach_prop_enabled is False

    # Flux CLI complet : init -> concept -> pose avec --pose_prompt
    projects_dir = tmp_path / "projects"
    runs_dir = tmp_path / "runs"

    assert (
        main(
            [
                "--mode",
                "init",
                "--project",
                "intent_demo",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--mode",
                "concept",
                "--project",
                "intent_demo",
                "--entity",
                "char_alice",
                "--prompt",
                "anime heroine",
                "--num_variations",
                "1",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
                "--fast_dev_run",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--mode",
                "pose",
                "--project",
                "intent_demo",
                "--scene",
                "alice_wave",
                "--entity",
                "char_alice",
                "--pose_prompt",
                "Gros plan, sourire, salue",
                "--projects_dir",
                str(projects_dir),
                "--runs_dir",
                str(runs_dir),
            ]
        )
        == 0
    )

    store = SceneStore(ProjectManager(projects_dir), "intent_demo")
    saved = store.load_scene("alice_wave")
    assert saved.camera.framing_preset == "closeup"
    assert saved.entities[0].expression_tag == "happy"
    assert "happy" in saved.render_overrides.scene_prompt_delta
    assert any(t.effector_node == "hand_r" for t in saved.entities[0].ik_targets)
