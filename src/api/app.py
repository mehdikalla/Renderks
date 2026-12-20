"""src/api/app.py — Application FastAPI REST & WebSocket du studio Renderks."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from src.api.schemas import (
    BatchRerenderRequest,
    ChatMessage,
    ChatPromptRequest,
    ChatPromptResponse,
    ConceptGenerationResponse,
    CreateEntityConceptRequest,
    CreateProjectRequest,
    FileTreeNode,
    PassesPreviewRequest,
    PassesPreviewResponse,
    ProjectSummary,
    RenderSceneRequest,
    RenderSceneResponse,
    SaveSceneRequest,
    TestLLMRequest,
    UpdateEntityLoraRequest,
    UpdateStyleRequest,
    ValidateConceptRequest,
    ValidateConceptResponse,
    ViewportActionRequest,
    ViewportStateDTO,
)
from src.api.settings_store import AppSettingsUpdate, AppSettingsView, ConnectionTestResult
from src.api.studio_service import StudioService
from src.schemas import AppConfig, EntitySchema, ProjectSchema, SceneStateSchema


class WebSocketHub:
    """Diffuse l'etat du viewport 3D aux clients web connectes."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket) -> None:
        """Accepte et enregistre un client WebSocket."""
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        """Desinscrit un client WebSocket."""
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast_state(self, state: ViewportStateDTO) -> None:
        """Envoie l'etat 3D courant a tous les clients connectes."""
        async with self._lock:
            targets = list(self._connections)
        if not targets:
            return
        payload = {"type": "state", "data": state.model_dump(mode="json")}
        stale: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        if stale:
            async with self._lock:
                for ws in stale:
                    self._connections.discard(ws)


def create_app(
    config: AppConfig | None = None,
    config_path: Path = Path("config.yaml"),
    env_path: Path = Path(".env"),
    frontend_dist_dir: Path | None = None,
    initial_template: str = "humanoid_anime",
) -> FastAPI:
    """Construit l'application FastAPI complete avec REST, WebSocket 3D et frontend SPA."""
    app = FastAPI(title="Renderks Studio API", version="1.0.0")
    studio = StudioService(
        config=config,
        config_path=config_path,
        env_path=env_path,
        initial_template=initial_template,
    )
    hub = WebSocketHub()
    app.state.studio = studio
    app.state.ws_hub = hub

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(FileNotFoundError)
    async def _handle_not_found(_: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(FileExistsError)
    async def _handle_conflict(_: Request, exc: FileExistsError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _handle_bad_request(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(KeyError)
    async def _handle_key_error(_: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(RuntimeError)
    async def _handle_runtime_error(_: Request, exc: RuntimeError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    # ------------------------------------------------------------------
    # Sante & Reglages API
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/settings", response_model=AppSettingsView)
    def get_settings() -> AppSettingsView:
        return studio.get_settings_view()

    @app.put("/api/settings", response_model=AppSettingsView)
    def put_settings(patch: AppSettingsUpdate) -> AppSettingsView:
        return studio.update_settings(patch)

    @app.post("/api/settings/test-llm", response_model=ConnectionTestResult)
    def post_test_llm(req: TestLLMRequest | None = None) -> ConnectionTestResult:
        return studio.test_llm_connection(req)

    # ------------------------------------------------------------------
    # Projets, Style & Arborescence
    # ------------------------------------------------------------------
    @app.get("/api/projects", response_model=list[ProjectSummary])
    def list_projects() -> list[ProjectSummary]:
        return studio.list_project_summaries()

    @app.post("/api/projects", response_model=ProjectSchema)
    def create_project(req: CreateProjectRequest) -> ProjectSchema:
        return studio.create_project(req)

    @app.post("/api/projects/{project_id}/open", response_model=ProjectSchema)
    async def open_project(project_id: str) -> ProjectSchema:
        project, vp_state = studio.open_project(project_id)
        await hub.broadcast_state(vp_state)
        return project

    @app.get("/api/projects/{project_id}", response_model=ProjectSchema)
    def get_project(project_id: str) -> ProjectSchema:
        return studio.get_project(project_id)

    @app.put("/api/projects/{project_id}/style", response_model=ProjectSchema)
    def update_project_style(project_id: str, req: UpdateStyleRequest) -> ProjectSchema:
        return studio.update_project_style(project_id, req)

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str) -> dict[str, bool]:
        studio.delete_project(project_id)
        return {"deleted": True}

    @app.get("/api/projects/{project_id}/tree", response_model=FileTreeNode)
    def get_project_tree(project_id: str) -> FileTreeNode:
        return studio.get_project_tree(project_id)

    @app.get("/api/projects/{project_id}/files")
    def get_project_file(
        project_id: str,
        path: str = Query(..., min_length=1),
    ) -> FileResponse:
        target = studio.resolve_project_file(project_id, path)
        return FileResponse(target)

    @app.get("/api/projects/{project_id}/files/text")
    def get_project_file_text(
        project_id: str,
        path: str = Query(..., min_length=1),
    ) -> PlainTextResponse:
        target = studio.resolve_project_file(project_id, path)
        return PlainTextResponse(target.read_text(encoding="utf-8", errors="replace"))

    # ------------------------------------------------------------------
    # Entites & Concepts
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/entities", response_model=list[EntitySchema])
    def list_entities(project_id: str) -> list[EntitySchema]:
        return studio.list_entities(project_id)

    @app.post(
        "/api/projects/{project_id}/entities/concept",
        response_model=ConceptGenerationResponse,
    )
    async def generate_concept(
        project_id: str,
        req: CreateEntityConceptRequest,
    ) -> ConceptGenerationResponse:
        res = studio.generate_entity_concept(project_id, req)
        await hub.broadcast_state(studio.get_viewport_state())
        return res

    @app.post(
        "/api/projects/{project_id}/entities/{entity_id}/validate",
        response_model=ValidateConceptResponse,
    )
    def validate_concept(
        project_id: str,
        entity_id: str,
        req: ValidateConceptRequest,
    ) -> ValidateConceptResponse:
        return studio.validate_entity_concept(project_id, entity_id, req.variation_id)

    @app.post(
        "/api/projects/{project_id}/entities/{entity_id}/load",
        response_model=ViewportStateDTO,
    )
    async def load_entity(project_id: str, entity_id: str) -> ViewportStateDTO:
        state = studio.load_entity(project_id, entity_id)
        await hub.broadcast_state(state)
        return state

    @app.put(
        "/api/projects/{project_id}/entities/{entity_id}/lora",
        response_model=EntitySchema,
    )
    def update_entity_lora(
        project_id: str,
        entity_id: str,
        req: UpdateEntityLoraRequest,
    ) -> EntitySchema:
        return studio.update_entity_lora(project_id, entity_id, req)

    @app.delete("/api/projects/{project_id}/entities/{entity_id}")
    def delete_entity(project_id: str, entity_id: str) -> dict[str, bool]:
        studio.delete_entity(project_id, entity_id)
        return {"deleted": True}

    # ------------------------------------------------------------------
    # Scenes, Passes, Rendu Ren'Py & Batch
    # ------------------------------------------------------------------
    @app.get("/api/projects/{project_id}/scenes", response_model=list[SceneStateSchema])
    def list_scenes(project_id: str) -> list[SceneStateSchema]:
        return studio.list_scenes(project_id)

    @app.post("/api/projects/{project_id}/scenes", response_model=SceneStateSchema)
    def save_scene(project_id: str, req: SaveSceneRequest) -> SceneStateSchema:
        return studio.save_scene(project_id, req)

    @app.post(
        "/api/projects/{project_id}/scenes/{scene_id}/load",
        response_model=ViewportStateDTO,
    )
    async def load_scene(project_id: str, scene_id: str) -> ViewportStateDTO:
        state = studio.load_scene(project_id, scene_id)
        await hub.broadcast_state(state)
        return state

    @app.delete("/api/projects/{project_id}/scenes/{scene_id}")
    def delete_scene(project_id: str, scene_id: str) -> dict[str, bool]:
        studio.delete_scene(project_id, scene_id)
        return {"deleted": True}

    @app.post("/api/viewport/passes-preview", response_model=PassesPreviewResponse)
    def preview_passes(req: PassesPreviewRequest | None = None) -> PassesPreviewResponse:
        return studio.preview_live_passes(req or PassesPreviewRequest())

    @app.post("/api/projects/{project_id}/render", response_model=RenderSceneResponse)
    def render_scene(project_id: str, req: RenderSceneRequest) -> RenderSceneResponse:
        return studio.render_and_export(project_id, req)

    @app.post("/api/projects/{project_id}/batch")
    def batch_rerender(
        project_id: str,
        req: BatchRerenderRequest | None = None,
    ) -> dict[str, Any]:
        return studio.run_batch_rerender(project_id, req or BatchRerenderRequest())

    # ------------------------------------------------------------------
    # Viewport 3D & WebSocket
    # ------------------------------------------------------------------
    @app.get("/api/viewport/state", response_model=ViewportStateDTO)
    def get_viewport_state() -> ViewportStateDTO:
        return studio.get_viewport_state()

    @app.post("/api/viewport/action", response_model=ViewportStateDTO)
    async def post_viewport_action(req: ViewportActionRequest) -> ViewportStateDTO:
        state = studio.apply_viewport_action(req.action, req.payload)
        await hub.broadcast_state(state)
        return state

    @app.websocket("/ws/viewport")
    async def ws_viewport(websocket: WebSocket) -> None:
        await hub.connect(websocket)
        try:
            initial = studio.get_viewport_state()
            await websocket.send_json({"type": "state", "data": initial.model_dump(mode="json")})
            while True:
                raw_msg = await websocket.receive_json()
                try:
                    req = ViewportActionRequest.model_validate(raw_msg)
                    next_state = studio.apply_viewport_action(req.action, req.payload)
                except (ValidationError, ValueError, KeyError) as exc:
                    await websocket.send_json({"type": "error", "detail": str(exc)})
                    continue
                await hub.broadcast_state(next_state)
        except WebSocketDisconnect:
            await hub.disconnect(websocket)

    # ------------------------------------------------------------------
    # Chat d'intention 3D
    # ------------------------------------------------------------------
    @app.get("/api/chat/history", response_model=list[ChatMessage])
    def get_chat_history(project_id: str | None = None) -> list[ChatMessage]:
        return studio.get_chat_history(project_id)

    @app.delete("/api/chat/history")
    def delete_chat_history(project_id: str | None = None) -> dict[str, bool]:
        studio.clear_chat_history(project_id)
        return {"cleared": True}

    @app.post("/api/chat", response_model=ChatPromptResponse)
    async def post_chat_prompt(
        req: ChatPromptRequest,
        project_id: str | None = None,
    ) -> ChatPromptResponse:
        res = studio.handle_chat_prompt(req, project_id=project_id)
        await hub.broadcast_state(res.viewport_state)
        return res

    # ------------------------------------------------------------------
    # Service des fichiers statiques frontend (build Vite)
    # ------------------------------------------------------------------
    dist_dir = frontend_dist_dir or Path("frontend/dist")
    index_file = dist_dir / "index.html"
    if dist_dir.is_dir() and index_file.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend_assets")

        @app.get("/", include_in_schema=False)
        def serve_spa_root() -> FileResponse:
            return FileResponse(index_file)

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith(("api/", "ws/")):
                raise HTTPException(status_code=404, detail="Route API introuvable.")
            candidate = (dist_dir / full_path).resolve()
            if (
                candidate.is_file()
                and candidate.is_relative_to(dist_dir.resolve())
            ):
                return FileResponse(candidate)
            return FileResponse(index_file)

    return app
