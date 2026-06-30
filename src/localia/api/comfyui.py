"""Client API ComfyUI — déchargement VRAM."""

from __future__ import annotations

import httpx

COMFYUI_BASE = "http://127.0.0.1:8188"


class ComfyUIClient:
    """Client async minimal pour l'API ComfyUI."""

    def __init__(self, base_url: str = COMFYUI_BASE) -> None:
        self.base_url = base_url

    async def free_memory(self) -> bool:
        """Décharge les modèles ComfyUI de la VRAM."""
        async with httpx.AsyncClient(timeout=httpx.Timeout(15)) as client:
            resp = await client.post(
                f"{self.base_url}/api/free",
                json={"unload_models": True, "free_memory": True},
            )
            return resp.status_code == 200

    async def is_alive(self) -> bool:
        """Vérifie si le serveur ComfyUI est en ligne."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(3)) as client:
                resp = await client.get(f"{self.base_url}/")
                return resp.status_code == 200
        except Exception:
            return False
