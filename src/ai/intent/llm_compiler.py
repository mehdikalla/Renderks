"""src/ai/intent/llm_compiler.py — Compilateur d'intention par API externe (OpenAI / Gemini)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

import httpx

from src.ai.intent.base import POSE_PRESETS, BaseIntentCompiler, IntentContext
from src.ai.intent.rule_compiler import RuleIntentCompiler
from src.schemas import KinematicCommandBatch, LLMProviderType
from src.utils.logging_utils import log_warning

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    parsed = json.loads(cleaned)
    if isinstance(parsed, list):
        return {"commands": parsed}
    if not isinstance(parsed, dict):
        raise ValueError("La reponse LLM doit contenir un objet JSON.")
    return parsed


def _build_system_prompt(context: IntentContext) -> str:
    presets_str = ", ".join(POSE_PRESETS)
    nodes_str = ", ".join(context.available_nodes) or "(aucun)"
    sockets_str = ", ".join(context.available_sockets) or "(aucun)"
    pos_lines = [
        f"  - {nid}: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]"
        for nid, pos in list(context.current_node_positions.items())[:20]
    ]
    positions_block = "\n".join(pos_lines) if pos_lines else "  (aucune)"

    return (
        "Tu es un compilateur d'intentions 3D deterministes pour Renderks.\n"
        "Traduis l'instruction utilisateur en un objet JSON STRICT contenant la cle 'commands'.\n"
        "Repere 3D : Y-up, +Z devant le personnage, +X cote gauche du personnage, "
        "-X cote droit du personnage, unites en metres.\n"
        f"Instance cible : '{context.instance_id}' (template='{context.template_id}', "
        f"height_m={context.height_m:.2f}, active_framing='{context.active_framing}').\n"
        f"Noeuds disponibles : {nodes_str}\n"
        f"Sockets disponibles : {sockets_str}\n"
        f"Positions monde actuelles :\n{positions_block}\n\n"
        "Actions autorisees dans chaque element de 'commands' :\n"
        "1. apply_pose_preset : {action, instance_id, preset_name} "
        f"(preset_name parmi : {presets_str})\n"
        "2. set_ik_target : {action, instance_id, node_id, "
        "target_position: [x,y,z], pole_vector?: [x,y,z]}\n"
        "3. set_look_at : {action, instance_id, node_id: 'head', target_position: [x,y,z]}\n"
        "4. set_fk_rotation : {action, instance_id, node_id, target_rotation_xyzw: [x,y,z,w]}\n"
        "5. set_framing : {action, instance_id, framing_preset} "
        "(framing_preset parmi : closeup, bust, waist, full_body, three_quarter)\n"
        "6. attach_socket : {action, instance_id, socket_id}\n"
        "7. set_expression : {action, instance_id, expression_tag}\n\n"
        "Reponds UNIQUEMENT par un JSON valide de la forme : {\"commands\": [...]}. "
        "Aucun texte hors JSON."
    )


class LLMIntentCompiler(BaseIntentCompiler):
    """Compilateur d'intention par API HTTP externe (OpenAI-compatible ou Gemini)."""

    name: Literal["rule_compiler", "llm_compiler"] = "llm_compiler"

    def __init__(
        self,
        provider: LLMProviderType = "openai",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        fallback_to_rule: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.provider: LLMProviderType = provider
        if provider == "gemini":
            self.model = model or "gemini-2.5-flash"
            self.base_url = (base_url or _DEFAULT_GEMINI_BASE_URL).rstrip("/")
            self._env_key_name = "GEMINI_API_KEY"
        else:
            self.model = model or "gpt-4o-mini"
            self.base_url = (base_url or _DEFAULT_OPENAI_BASE_URL).rstrip("/")
            self._env_key_name = "OPENAI_API_KEY"

        self._api_key = api_key
        self.timeout_s = timeout_s
        self.fallback_to_rule = fallback_to_rule
        self.transport = transport

    def _resolve_api_key(self) -> str | None:
        key = self._api_key if self._api_key is not None else os.environ.get(self._env_key_name)
        if key is None:
            return None
        stripped = key.strip()
        return stripped if stripped else None

    def compile(self, prompt: str, context: IntentContext) -> KinematicCommandBatch:
        """Appelle l'API LLM configuree pour produire un KinematicCommandBatch valide."""
        api_key = self._resolve_api_key()
        if api_key is None:
            msg = (
                f"Cle API '{self._env_key_name}' absente pour le fournisseur '{self.provider}'."
            )
            if self.fallback_to_rule:
                log_warning(f"{msg} Repli sur RuleIntentCompiler.")
                return RuleIntentCompiler().compile(prompt, context)
            raise RuntimeError(msg)

        try:
            raw_text = self._request_completion(prompt=prompt, context=context, api_key=api_key)
            payload = _extract_json_payload(raw_text)
            payload["source"] = "llm_compiler"
            payload["raw_prompt"] = prompt
            return KinematicCommandBatch.model_validate(payload)
        except Exception as exc:
            err_msg = f"Echec compilation LLM ({self.provider}/{self.model}) : {exc}"
            if self.fallback_to_rule:
                log_warning(f"{err_msg}. Repli sur RuleIntentCompiler.")
                return RuleIntentCompiler().compile(prompt, context)
            raise RuntimeError(err_msg) from exc

    def _request_completion(self, prompt: str, context: IntentContext, api_key: str) -> str:
        system_prompt = _build_system_prompt(context)
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
            if self.provider == "gemini":
                url = f"{self.base_url}/models/{self.model}:generateContent"
                headers = {
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                }
                body: dict[str, Any] = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": 0.0,
                        "responseMimeType": "application/json",
                    },
                }
                resp = client.post(url, headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
                candidates = data.get("candidates")
                if not isinstance(candidates, list) or not candidates:
                    raise ValueError("Reponse Gemini sans candidat.")
                content = candidates[0].get("content", {})
                parts = content.get("parts", [])
                if not parts or "text" not in parts[0]:
                    raise ValueError("Reponse Gemini sans texte.")
                return str(parts[0]["text"])

            url = f"{self.base_url}/chat/completions"
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            }
            body = {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            }
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("Reponse OpenAI sans choix.")
            message = choices[0].get("message", {})
            if "content" not in message or message["content"] is None:
                raise ValueError("Reponse OpenAI sans contenu.")
            return str(message["content"])

    @staticmethod
    def test_connection(
        provider: LLMProviderType,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> tuple[bool, str]:
        """Verifie la joignabilite et l'authentification de l'API externe sans exposer la cle."""
        env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        resolved_key = (api_key if api_key is not None else os.environ.get(env_var, "")).strip()
        if not resolved_key:
            return False, f"Cle API '{env_var}' manquante."

        if provider == "gemini":
            root = (base_url or _DEFAULT_GEMINI_BASE_URL).rstrip("/")
            url = f"{root}/models/{model}"
            headers = {"x-goog-api-key": resolved_key}
        else:
            root = (base_url or _DEFAULT_OPENAI_BASE_URL).rstrip("/")
            url = f"{root}/models"
            headers = {"Authorization": f"Bearer {resolved_key}"}

        try:
            with httpx.Client(timeout=timeout_s, transport=transport) as client:
                resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                return True, f"Connexion {provider} ({model}) validee (HTTP 200)."
            return False, f"Echec connexion {provider} ({model}) : HTTP {resp.status_code}."
        except Exception as exc:
            return False, f"Echec reseau {provider} ({model}) : {type(exc).__name__}."
