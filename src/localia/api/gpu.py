"""Détection de la VRAM GPU disponible + utilitaires."""

from __future__ import annotations

import asyncio
import os
import shutil
import re
import glob
from dataclasses import dataclass


@dataclass
class GpuInfo:
    """Infos VRAM d'un GPU."""
    total: int = 0       # octets
    used: int = 0        # octets
    free: int = 0        # octets


async def detect_gpu_vram() -> int:
    """Retourne la VRAM totale de la carte graphique en octets.
    
    Essaie nvidia-smi, puis rocm-smi, puis fallback 8 GiB.
    """
    info = await get_gpu_info()
    if info and info.total > 0:
        return info.total
    return 8 * 1024**3


async def get_gpu_info() -> GpuInfo | None:
    """Retourne les infos VRAM complètes (total, used, free) en une seule requête."""
    # 1. NVIDIA
    if shutil.which("nvidia-smi"):
        info = await _nvidia_info()
        if info:
            return info

    # 2. AMD ROCm
    if shutil.which("rocm-smi"):
        info = await _rocm_info()
        if info:
            return info

    return None


async def get_gpu_used_vram() -> int:
    """Retourne la VRAM actuellement utilisée (toutes applications confondues)."""
    info = await get_gpu_info()
    return info.used if info else 0


async def get_processes_vram() -> list[tuple[str, int]]:
    """Retourne la liste (nom_processus, MiB utilisés) depuis nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode != 0:
            return []
        results = []
        for line in stdout.decode().strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(", ")
            if len(parts) >= 3:
                name = parts[1].strip()
                try:
                    mib = float(parts[2].replace(",", "."))
                except ValueError:
                    mib = 0
                results.append((name, int(mib * 1024 * 1024)))
        return results
    except Exception:
        return []


async def get_ollama_process_vram() -> int:
    """Retourne la VRAM utilisée par le processus llama-server/Ollama (octets)."""
    procs = await get_processes_vram()
    total = 0
    for name, vram in procs:
        if "llama-server" in name or "ollama" in name.lower():
            total += vram
    return total


async def _nvidia_info() -> GpuInfo | None:
    """Parse nvidia-smi pour obtenir used + total."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            text = stdout.decode().strip()
            line = text.split("\n")[0].strip()
            parts = [float(x.replace(",", ".")) for x in line.split(",")]
            if len(parts) >= 2:
                return GpuInfo(
                    used=int(parts[0] * 1024 * 1024),
                    total=int(parts[1] * 1024 * 1024),
                    free=int(parts[2] * 1024 * 1024) if len(parts) >= 3 else 0,
                )
    except Exception:
        pass
    return None


async def _rocm_info() -> GpuInfo | None:
    """Parse rocm-smi pour obtenir used + total."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "rocm-smi", "--showmeminfo", "vram",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            text = stdout.decode()
            match_total = re.search(r"VRAM Total Memory.*?(\d+)\s*(?:MiB|MB)", text, re.IGNORECASE)
            match_used = re.search(r"VRAM Total Used.*?(\d+)\s*(?:MiB|MB)", text, re.IGNORECASE)
            if match_total:
                total = int(match_total.group(1)) * 1024 * 1024
                used = int(match_used.group(1)) * 1024 * 1024 if match_used else 0
                return GpuInfo(total=total, used=used, free=total - used)
    except Exception:
        pass
    return None


async def _nvidia_vram() -> int | None:
    """(déprécié) Parse nvidia-smi pour obtenir la VRAM totale en octets."""
    info = await _nvidia_info()
    return info.total if info else None


async def _rocm_vram() -> int | None:
    """(déprécié) Parse rocm-smi pour obtenir la VRAM totale en octets."""
    info = await _rocm_info()
    return info.total if info else None


def fmt_bytes(b: int) -> str:
    """Formate un nombre d'octets en chaîne lisible."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(b) < 1024:
            return f"{b:.1f} {unit}"
        b /= 1024
    return f"{b:.1f} PiB"


def _find_ollama_pid() -> int | None:
    """Trouve le PID du processus ollama serve."""
    for path in glob.glob("/proc/*/cmdline"):
        try:
            with open(path, "rb") as f:
                cmdline = f.read().decode(errors="replace")
            if "ollama" in cmdline and "serve" in cmdline:
                pid = int(path.split("/")[2])
                return pid
        except Exception:
            continue
    return None


def get_ollama_env() -> dict[str, str]:
    """Lit les variables d'environnement du processus ollama serve."""
    pid = _find_ollama_pid()
    if not pid:
        return {}
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read().decode(errors="replace")
        env = {}
        for item in raw.split("\x00"):
            if "=" in item:
                k, v = item.split("=", 1)
                env[k] = v
        return env
    except Exception:
        return {}


def get_ollama_kv_cache_type() -> str:
    """Retourne le type de KV cache actuel (q4_0, q8_0, f16 ou 'inconnu').
    
    Cherche dans :
    1. /proc/<pid>/environ du processus llama-server
    2. systemctl show ollama -p Environment
    3. Fichier de config systemd
    """
    # 1. Via /proc du processus (cherche aussi les enfants/llama-server)
    for path in glob.glob("/proc/*/cmdline"):
        try:
            with open(path, "rb") as f:
                cmdline = f.read().decode(errors="replace")
            if "ollama" in cmdline or "llama-server" in cmdline:
                pid = path.split("/")[2]
                try:
                    with open(f"/proc/{pid}/environ", "rb") as f:
                        raw = f.read().decode(errors="replace")
                    for item in raw.split("\x00"):
                        if item.startswith("OLLAMA_KV_CACHE_TYPE="):
                            return item.split("=", 1)[1]
                except Exception:
                    pass
        except Exception:
            continue

    # 2. Via systemctl show
    try:
        import subprocess
        r = subprocess.run(
            ["systemctl", "show", "ollama", "-p", "Environment"],
            capture_output=True, text=True, timeout=5
        )
        for part in r.stdout.split():
            if part.startswith("OLLAMA_KV_CACHE_TYPE="):
                return part.split("=", 1)[1]
    except Exception:
        pass

    # 3. Fallback : défaut Ollama
    return "q8_0"


async def restart_ollama_with_kv_cache(cache_type: str) -> tuple[bool, str]:
    """Redémarre Ollama avec un nouveau KV cache type.
    
    Détecte si Ollama tourne en service systemd ou process user.
    """
    try:
        # 1. Arrêter les modèles chargés (sans sudo)
        proc = await asyncio.create_subprocess_exec(
            "ollama", "stop",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()
        await asyncio.sleep(1)

        pid = _find_ollama_pid()
        if pid:
            # Service systemd → créer un override propre (sans écraser l'existant !)
            cmd = (
                f"mkdir -p /etc/systemd/system/ollama.service.d && "
                f"grep -q 'OLLAMA_KV_CACHE_TYPE' /etc/systemd/system/ollama.service.d/kv-cache.conf 2>/dev/null || "
                f"echo 'Environment=OLLAMA_KV_CACHE_TYPE={cache_type}' >> /etc/systemd/system/ollama.service.d/kv-cache.conf && "
                f"sed -i 's/Environment=OLLAMA_KV_CACHE_TYPE=.*/Environment=OLLAMA_KV_CACHE_TYPE={cache_type}/' /etc/systemd/system/ollama.service.d/kv-cache.conf && "
                f"systemctl daemon-reload && "
                f"systemctl restart ollama"
            )
            proc = await asyncio.create_subprocess_exec(
                "pkexec", "sh", "-c", cmd,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            _, stderr = await proc.communicate()
            if proc.returncode != 0:
                err = stderr.decode()[:200] if stderr else "annulé"
                return False, f"Échec systemd : {err}"
            await asyncio.sleep(3)

        else:
            # Process user → relancer simplement avec la variable
            env = os.environ.copy()
            env["OLLAMA_KV_CACHE_TYPE"] = cache_type
            asyncio.create_subprocess_exec(
                "ollama", "serve",
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.sleep(3)

        # Vérifier que c'est reparti
        if _find_ollama_pid():
            return True, f"✅ Ollama redémarré avec KV cache = {cache_type}"
        else:
            return False, "Ollama ne s'est pas relancé"

    except Exception as e:
        return False, str(e)
