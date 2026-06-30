"""Client API Ollama via httpx."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import httpx

OLLAMA_BASE = "http://127.0.0.1:11434"


@dataclass
class ModelDetails:
    """Détails complets d'un modèle (issus de /api/show)."""

    name: str = ""
    num_ctx: int = 2048
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    num_predict: int = -1  # -1 = illimité
    stop: list[str] = field(default_factory=list)
    system: str = ""
    template: str = ""
    modelfile: str = ""
    model_info: dict = field(default_factory=dict)

    @classmethod
    def from_api(cls, data: dict[str, Any], name: str = "") -> ModelDetails:
        # Parser le champ "parameters" (format texte: "clé    valeur\n")
        params = cls._parse_parameters(data.get("parameters", ""))

        return cls(
            name=name,
            num_ctx=params.get("num_ctx", 2048),
            temperature=params.get("temperature", 0.7),
            top_k=params.get("top_k", 40),
            top_p=params.get("top_p", 0.9),
            repeat_penalty=params.get("repeat_penalty", 1.1),
            num_predict=params.get("num_predict", -1),
            stop=params.get("stop", []),
            system=data.get("system", ""),
            template=data.get("template", ""),
            modelfile=data.get("modelfile", ""),
            model_info=data.get("model_info", {}),
        )

    @staticmethod
    def _parse_parameters(text: str) -> dict[str, Any]:
        """Parse le champ 'parameters' au format 'clé    valeur'."""
        import re
        result: dict[str, Any] = {}
        for line in text.strip().split("\n"):
            m = re.match(r"(\S+)\s+(.+)", line.strip())
            if not m:
                continue
            key, val = m.group(1), m.group(2).strip()
            # Essayer de convertir en int/float
            try:
                result[key] = int(val)
            except ValueError:
                try:
                    result[key] = float(val)
                except ValueError:
                    result[key] = val  # garder en string (ex: stop)
        return result


@dataclass
class RunningModel:
    """Modèle actuellement chargé en mémoire (/api/ps)."""

    name: str = ""
    size_vram: int = 0  # octets (portion GPU)
    size_total: int = 0  # octets (total RAM+VRAM)
    context_length: int = 0  # taille du contexte actif
    expires_at: str = ""

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> RunningModel:
        return cls(
            name=data.get("name", ""),
            size_vram=data.get("size_vram", 0),
            size_total=data.get("size", 0),
            context_length=data.get("context_length", 0),
            expires_at=data.get("expires_at", ""),
        )


@dataclass
class LocalModel:
    """Modèle local disponible (/api/tags)."""

    name: str = ""
    modified_at: str = ""
    size: int = 0  # octets


class OllamaClient:
    """Client async pour l'API REST Ollama."""

    def __init__(self, base_url: str = OLLAMA_BASE) -> None:
        self.base_url = base_url

    async def _get(self, path: str) -> Any:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10)) as client:
            resp = await client.get(f"{self.base_url}{path}")
            resp.raise_for_status()
            return resp.json()

    async def _post(self, path: str, json_data: dict | None = None) -> Any:
        async with httpx.AsyncClient(timeout=httpx.Timeout(10)) as client:
            resp = await client.post(
                f"{self.base_url}{path}", json=json_data
            )
            resp.raise_for_status()
            return resp.json()

    # ── Modèles locaux ──────────────────────────────────────────

    async def list_models(self) -> list[LocalModel]:
        data = await self._get("/api/tags")
        models = []
        for m in data.get("models", []):
            models.append(LocalModel(
                name=m.get("name", "?"),
                modified_at=m.get("modified_at", ""),
                size=m.get("size", 0),
            ))
        return sorted(models, key=lambda x: x.name)

    # ── Modèles en cours d'exécution ────────────────────────────

    async def running_models(self) -> list[RunningModel]:
        data = await self._get("/api/ps")
        models = []
        for m in data.get("models", []):
            models.append(RunningModel.from_api(m))
        return models

    # ── Détails d'un modèle ─────────────────────────────────────

    async def show_model(self, name: str) -> ModelDetails:
        data = await self._post("/api/show", {"name": name})
        return ModelDetails.from_api(data, name=name)

    async def show_model_raw(self, name: str) -> dict[str, Any]:
        """Retourne la réponse brute de /api/show (dict complet)."""
        return await self._post("/api/show", {"name": name})

    # ── Arrêt ───────────────────────────────────────────────────

    async def stop_model(self, name: str) -> bool:
        """Arrête un modèle spécifique. `ollama stop <name>`."""
        async with httpx.AsyncClient(timeout=httpx.Timeout(10)) as client:
            resp = await client.post(
                f"{self.base_url}/api/generate",
                json={"model": name, "keep_alive": 0},
            )
        return resp.status_code == 200

    async def stop_all(self) -> None:
        """Équivalent de `ollama stop` (décharge tout)."""
        # L'API Ollama n'a pas d'endpoint "stop all" natif.
        # On appelle chaque modèle chargé avec keep_alive=0.
        running = await self.running_models()
        for model in running:
            await self.stop_model(model.name)
