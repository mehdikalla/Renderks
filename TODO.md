# Plan d'implementation Renderks (TODO)

Suivi d'avancement des jalons du pipeline hybride **3D deterministe -> Rendu artistique IA -> Export 2D Ren'Py**.

## Jalon 0 - Initialisation Git et socle de configuration
- [x] Initialisation du depot Git local (`main`) et liaison vers `mehdikalla/Renderks`.
- [x] Mise en place de `.clinerules`, `.gitignore`, `config.yaml`, `requirements.txt`, `requirements-ai.txt` et `env.yml`.
- [x] Mise en place des scripts lanceurs `scripts/run.sh` et `scripts/setup_vastai.sh`.
- [x] Creation de l'environnement virtuel local `.venv` et validation des imports de base.

## Jalon 1 - Socle projet, schemas Pydantic et persistance (`src/schemas`, `src/project`, `src/utils`, `main.py`)
- [x] Implementation des schemas Pydantic v2 (`config`, `project`, `entity`, `kinematics`, `scene`, `contracts`).
- [x] Implementation de `ProjectManager`, `EntityRegistry`, `SceneStore` et du calcul SHA-256 (`hashing.py`) pour le dirty tracking.
- [x] Implementation des utilitaires (`seed`, `logging_utils`, `memory_profiler`, `io_utils`) et du point d'entree `main.py` avec imports PyTorch paresseux et `--fast_dev_run`.
- [x] Tests unitaires `test_project_hashing.py`.

## Jalon 2 - Noyau 3D deterministe (`src/core3d`)
- [x] Mathematiques SE(3), quaternions `(x, y, z, w)`, decomposition Swing-Twist et projection camera pin-hole.
- [x] Graphe cinematique DAG, detection de cycles, articulations typees, sockets et cinematique directe (FK).
- [x] Constructeur procedural (`RigBuilder`) et templates (`humanoid_anime`, `humanoid_realistic`, `prop_rigid`, `prop_articulated`, `decor_stage`) incluant le preset tenue `none` (proxy anatomique nu) et les reperes faciaux en relief.
- [x] Solveurs IK contraints (`dls` avec projection nullspace, `fabrik`, `ccd`).
- [x] Heuristiques physiques et de cadrage (`grounding`, `balance`, `collision`, `framing`).
- [x] Tests unitaires `test_core3d_dag.py`, `test_core3d_ik.py`, `test_heuristics.py`.

## Jalon 3 - Moteur de rendu des passes, backend mock et export Ren'Py (`src/renderer`, `src/exporter`)
- [x] Backend `moderngl` offscreen (EGL/OSMesa) + shaders GLSL (`depth`, `normal`, `segmentation` sans anti-aliasing, `alpha`, `crease`) + `openpose_pass`.
- [x] Backend `mock_backend` pour execution complete sans GPU en `--fast_dev_run` et CI.
- [x] Exporteur Ren'Py (`RenPyExporter`, `AnchorAligner`, templates Jinja2 `characters.rpy.j2` et `images.rpy.j2`) pour sprites complets alignes.
- [x] Tests `test_renderer_passes.py`, `test_renpy_exporter.py` et `test_e2e_mock_pipeline.py`.

## Jalon 4 - Pipeline IA artistique et workflows de production (`src/ai/backends`, `src/ai/postprocess`, `src/strategies`)
- [x] Backend `diffusers_sdxl` (Multi-ControlNet Depth/Normal/OpenPose, IP-Adapter Style + Identity, LoRA) et `regional_prompt` pilote par la passe `segmentation`.
- [x] Detourage hybride `trimap_cutout` guide par la passe `alpha` 3D.
- [x] Strategies completes : `project_init`, `entity_concept` (panel de variations puis validation), `pose_scene`, `render_export`, `batch_rerender`.
- [ ] Validation bout-en-bout sur instance GPU Vast.ai.

## Jalon 5 - Interface 3D Viser et compilateur d'intention par API externe (`src/ui`, `src/ai/intent`)
- [x] `PhysicsSandboxController` decouple avec historique Undo/Redo (`src/ui/controller.py`).
- [x] Viewport 3D interactif `Viser` pour visualiser physique, templates simples, gizmos IK/FK, CoM, collisions et cadrages Ren'Py (`main.py --mode ui`).
- [x] `rule_compiler` deterministe et `llm_compiler` unifie (API externe OpenAI-compatible et Gemini) avec validation JSON stricte par `core3d`.

## Jalon 6 - Studio Frontend Web (FastAPI + React + Three.js)
- [x] Etape 1 : Backend `IntentCompiler` (`src/ai/intent/`) et `SettingsStore` securise `.env` / `config.yaml` (`src/api/settings_store.py`).
- [x] Etape 2 : API REST FastAPI et flux WebSocket 3D (`src/api/`).
- [ ] Etape 3 : Frontend React IDE (menu projet, arborescence personnages, chat, parametres API & styles).
- [ ] Etape 4 : Viewport 3D Three.js interactif (`TransformControls`) et service unifie sur `main.py --mode ui`.
