# Renderks

Outil Python de production d'assets 2D pour **Ren'Py** fonde sur un pipeline hybride **3D deterministe -> Rendu artistique IA -> Export 2D Ren'Py**.

## Philosophie d'architecture

1. **Noyau 3D purement deterministe (`src/core3d/`)** : aucune dependance vers PyTorch ou des modeles generatifs. Repose sur un graphe cinematique acyclique (DAG), des articulations typees avec bornes Swing-Twist, des sockets d'attachement, un solveur IK contraint (DLS / FABRIK) et des heuristiques physiques (sol, equilibre, anti-collision, cadrage).
2. **Rendu artistique confine a l'IA (`src/ai/`)** : l'IA dessine l'image finale (style, encrage, textures, eclairage, identite des personnages) en s'appuyant sur les passes geometriques alignees produites par le moteur 3D (`depth`, `normal`, `segmentation`, `alpha`, `openpose`).
3. **Reproductibilite et re-rendu en batch** : chaque scene est sauvegardee sous forme d'etat JSON leger et versionne (empreintes SHA-256) afin de re-rendre tout un projet lorsque le style global evolue.

## Installation locale (developpement et tests CPU)

Creer et activer l'environnement virtuel local `.venv` (Python 3.13) :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Pour verifier le noyau et executer les tests rapides hors GPU :

```bash
pytest
```

Pour lancer le studio 3D interactif (3 onglets : **Physique 3D**, **Projet & Concept**, **Rendu & Ren'Py** — visualisation des templates, solveurs IK, bornes, CoM, collisions, panel de concepts, planche des 6 passes ModernGL, export `.rpy` et batch) :

```bash
.venv/bin/python main.py --mode ui
# ou via le lanceur :
./scripts/run.sh --ui --template humanoid_anime
```

Puis ouvrir `http://localhost:8080` dans le navigateur.

## Execution GPU sur Vast.ai

1. Louer une instance equipee d'une image **PyTorch** (CUDA pre-installe) avec au moins 30 Go de disque pour les poids SDXL / ControlNet / IP-Adapter.
2. Cloner le depot puis installer les dependances sans ecraser PyTorch CUDA :

```bash
git clone git@github.com:mehdikalla/Renderks.git
cd Renderks
bash scripts/setup_vastai.sh
```

3. Renseigner les cles API si vous utilisez le compilateur d'intention par API externe :

```bash
export OPENAI_API_KEY="..."   # ou GEMINI_API_KEY="..." selon config.yaml
```

4. Pour utiliser le viewport 3D **Viser** depuis votre poste local via tunnel SSH :

```bash
ssh -p <PORT_VAST> -L 8080:localhost:8080 root@<IP_VAST>
./scripts/run.sh --gpu 0 --ui
```

Puis ouvrir `http://localhost:8080` dans le navigateur local.
