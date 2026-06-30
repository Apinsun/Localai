# LocalIa

Surcouche GUI pour [Ollama](https://ollama.com) et [ComfyUI](https://github.com/comfyanonymous/ComfyUI) — monitoring VRAM, inspection des modèles chargés, et création interactive de nouveaux modèles via Modelfile.

## Features

- **📊 Dashboard VRAM** — Occupation VRAM par Ollama et ComfyUI avec barres de progression
- **🧠 Infos modèle** — Contexte max, température, repeat penalty, top-k/p, max tokens
- **🛑 Contrôles** — Stop Ollama (déchargement VRAM) et Free ComfyUI
- **🛠️ Modelfile Editor** — Création interactive de nouveaux modèles avec sliders pour tous les paramètres
- **🌙 Dark mode** — Thème sombre intégré
- **🔔 System tray** — L'appli tourne en fond, icône dans la barre système

## Prérequis

- Python ≥ 3.14
- [Poetry](https://python-poetry.org/)
- [Ollama](https://ollama.com) installé et en cours d'exécution (`ollama serve`)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (optionnel, pour la section déchargement)

## Installation

```bash
git clone https://github.com/Apinsun/localia.git
cd localia
poetry install
```

## Utilisation

```bash
poetry run localia
```

L'application démarre et se place dans la barre système. La fenêtre se rafraîchit automatiquement toutes les 5 secondes.

- **Dashboard** : visualise l'occupation VRAM, les paramètres du modèle chargé
- **Créer un modèle** : choisis un modèle de base, ajuste les sliders, puis **Build & Create**

## Licence

GPL-3.0
