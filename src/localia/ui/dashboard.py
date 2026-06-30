"""Dashboard : VRAM, modèle chargé, contexte, contrôles."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..api.ollama import OllamaClient, RunningModel, ModelDetails
from ..api.comfyui import ComfyUIClient
from ..api.gpu import (
    detect_gpu_vram, get_gpu_info, fmt_bytes,
    get_ollama_process_vram, get_ollama_kv_cache_type, restart_ollama_with_kv_cache,
)

if TYPE_CHECKING:
    from .main_window import MainWindow


class Dashboard(QWidget):
    """Panneau principal d'informations."""

    def __init__(self, parent: MainWindow | None = None) -> None:
        super().__init__(parent)
        self._main_win: MainWindow = parent  # type: ignore[assignment]
        self.ollama = OllamaClient()
        self.comfy = ComfyUIClient()
        self._gpu_total_vram: int = 8 * 1024**3  # sera mis à jour au 1er refresh
        self._setup_ui()

        # Rafraîchissement automatique toutes les 5 secondes
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(5000)
        self._refresh()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(14)

        # ── Section VRAM ────────────────────────────────────────
        vram_group = QGroupBox("📊 VRAM GPU")
        vram_layout = QVBoxLayout(vram_group)
        vram_layout.setSpacing(6)

        # Info texte
        self._vram_info = QLabel("Détection...")
        self._vram_info.setFont(QFont("", 12))
        vram_layout.addWidget(self._vram_info)

        # Barre de progression
        self._vram_bar = QProgressBar()
        self._vram_bar.setMinimum(0)
        self._vram_bar.setMaximum(100)
        self._vram_bar.setTextVisible(True)
        self._vram_bar.setFixedHeight(24)
        self._vram_bar.setFont(QFont("", 10))
        vram_layout.addWidget(self._vram_bar)

        # Détail : VRAM Ollama
        self._ollama_vram_label = QLabel()
        self._ollama_vram_label.setFont(QFont("", 11))
        vram_layout.addWidget(self._ollama_vram_label)

        # Répartition GPU/CPU
        self._gpu_cpu_label = QLabel()
        self._gpu_cpu_label.setFont(QFont("", 11))
        vram_layout.addWidget(self._gpu_cpu_label)

        layout.addWidget(vram_group)

        # ── Section KV Cache ───────────────────────────────────
        kv_group = QGroupBox("⚡ KV Cache")
        kv_layout = QHBoxLayout(kv_group)
        kv_layout.setSpacing(8)

        self._kv_cache_label = QLabel("Actuel : —")
        self._kv_cache_label.setFont(QFont("", 11))
        kv_layout.addWidget(self._kv_cache_label)

        self._kv_cache_combo = QComboBox()
        self._kv_cache_combo.addItems(["q4_0", "q8_0", "f16"])
        self._kv_cache_combo.setToolTip("Changer le type de KV cache (redémarre Ollama)")
        kv_layout.addWidget(self._kv_cache_combo)

        self._kv_restart_btn = QPushButton("🔄 Redémarrer")
        self._kv_restart_btn.setToolTip("Redémarre Ollama avec le KV cache sélectionné")
        self._kv_restart_btn.clicked.connect(self._on_restart_kv_cache)
        kv_layout.addWidget(self._kv_restart_btn)

        kv_layout.addStretch()
        layout.addWidget(kv_group)

        # ── Section Modèle chargé ───────────────────────────────
        model_group = QGroupBox("🧠 Modèle en cours")
        model_layout = QVBoxLayout(model_group)
        model_layout.setSpacing(6)

        self._model_name = QLabel("Aucun")
        self._model_name.setFont(QFont("", 13, QFont.Weight.Bold))

        self._ctx_label = QLabel("Contexte : — / —")
        self._temp_label = QLabel("Température : —")
        self._rep_pen_label = QLabel("Repeat penalty : —")
        self._max_tokens_label = QLabel("Réponse max : — tokens")
        self._top_p_label = QLabel("Top-P : —")
        self._top_k_label = QLabel("Top-K : —")

        for w in (
            self._ctx_label, self._temp_label, self._rep_pen_label,
            self._max_tokens_label, self._top_p_label, self._top_k_label,
        ):
            w.setFont(QFont("", 11))
            model_layout.addWidget(w)

        model_layout.addWidget(self._model_name)
        layout.addWidget(model_group)

        # ── Boutons d'action ────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        self._stop_ollama_btn = QPushButton("🛑 Stop Ollama")
        self._stop_ollama_btn.setFont(QFont("", 12))
        self._stop_ollama_btn.setMinimumHeight(36)
        self._stop_ollama_btn.clicked.connect(self._on_stop_ollama)
        btn_layout.addWidget(self._stop_ollama_btn)

        self._free_comfy_btn = QPushButton("🗑️ Free ComfyUI")
        self._free_comfy_btn.setFont(QFont("", 12))
        self._free_comfy_btn.setMinimumHeight(36)
        self._free_comfy_btn.clicked.connect(self._on_free_comfy)
        btn_layout.addWidget(self._free_comfy_btn)

        layout.addLayout(btn_layout)

        # ── Statut ──────────────────────────────────────────────
        self._status = QLabel("Connexion...")
        self._status.setFont(QFont("", 10))
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._status.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(self._status)

        layout.addStretch()

    # ── Refresh ─────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Lance le rafraîchissement (point d'entrée Qt → asyncio)."""
        asyncio.ensure_future(self._async_refresh())

    async def _async_refresh(self) -> None:
        try:
            # Infos GPU réelles (nvidia-smi) — une seule requête
            gpu_info = await get_gpu_info()
            if gpu_info and gpu_info.total > 0:
                self._gpu_total_vram = gpu_info.total

            # KV cache actuel
            kv_type = get_ollama_kv_cache_type()
            self._kv_cache_label.setText(f"Actuel : {kv_type}")
            self._kv_cache_combo.setCurrentText(kv_type)

            running = await self.ollama.running_models()

            # VRAM réelle du processus Ollama (nvidia-smi, plus fiable que /api/ps)
            ollama_real_vram = await get_ollama_process_vram()

            if running:
                try:
                    details = await self.ollama.show_model(running[0].name)
                except Exception:
                    details = None
            else:
                details = None

            self._update_vram(running, gpu_info, ollama_real_vram)
            self._update_model_details(details, running)

            comfy_ok = await self.comfy.is_alive()
            self._status.setText(
                f"Ollama : {'✅' if running else '⚪'} | "
                f"ComfyUI : {'✅' if comfy_ok else '❌'} | "
                f"Refresh : 5s"
            )
            self._status.setStyleSheet("color: green;")
        except Exception as e:
            self._status.setText(f"Erreur : {e}")
            self._status.setStyleSheet("color: red;")

    def _update_vram(self, models: list[RunningModel], gpu_info=None, ollama_real_vram: int = 0) -> None:
        # VRAM utilisée réelle (via nvidia-smi, toutes applis confondues)
        gpu_used = gpu_info.used if gpu_info else 0
        gpu_total = gpu_info.total if gpu_info and gpu_info.total > 0 else self._gpu_total_vram

        pct = int(gpu_used / gpu_total * 100) if gpu_total else 0

        self._vram_info.setText(
            f"VRAM utilisée : {fmt_bytes(gpu_used)} / {fmt_bytes(gpu_total)}  ({pct}%)"
        )
        self._vram_bar.setValue(min(pct, 100))

        # VRAM réelle du processus Ollama (nvidia-smi, pas /api/ps qui sous-estime)
        if ollama_real_vram > 0:
            self._ollama_vram_label.setText(
                f"  dont Ollama : {fmt_bytes(ollama_real_vram)}"
            )
        else:
            self._ollama_vram_label.setText("")

        # Répartition GPU/CPU du modèle Ollama (si chargé)
        if models:
            m = models[0]
            if m.size_total > 0:
                gpu_pct = m.size_vram / m.size_total * 100
                cpu_pct = 100 - gpu_pct
                self._gpu_cpu_label.setText(
                    f"Répartition Ollama : 🖥️ GPU {gpu_pct:.0f}%  |  💾 CPU {cpu_pct:.0f}%"
                )
            else:
                self._gpu_cpu_label.setText("Répartition : —")
        else:
            self._gpu_cpu_label.setText("")

    def _update_model_details(self, details: ModelDetails | None, running: list[RunningModel] | None = None) -> None:
        if running:
            ctx_from_ps = running[0].context_length
        else:
            ctx_from_ps = 0

        if details is None:
            # Fallback : si show_model a échoué, on affiche au moins le nom depuis /api/ps
            if running:
                m = running[0]
                self._model_name.setText(str(m.name))
                self._model_name.setStyleSheet("color: #f9e2af;")
                ctx_max = ctx_from_ps if ctx_from_ps else "—"
                self._ctx_label.setText(f"Contexte : ? / {ctx_max} tokens")
                self._temp_label.setText("Température : (show_model indisponible)")
                self._rep_pen_label.setText("Repeat penalty : —")
                self._max_tokens_label.setText(f"Taille : {fmt_bytes(m.size_total)}")
                self._top_p_label.setText("Top-P : —")
                self._top_k_label.setText("Top-K : —")
            else:
                self._model_name.setText("Aucun modèle chargé")
                self._model_name.setStyleSheet("color: gray;")
                self._ctx_label.setText("Contexte : — / —")
                self._temp_label.setText("Température : —")
                self._rep_pen_label.setText("Repeat penalty : —")
                self._max_tokens_label.setText("Réponse max : — tokens")
                self._top_p_label.setText("Top-P : —")
                self._top_k_label.setText("Top-K : —")
            return

        self._model_name.setText(str(details.name))
        self._model_name.setStyleSheet("color: #4ec9b0;")

        ctx_max = details.num_ctx if details.num_ctx else ctx_from_ps
        self._ctx_label.setText(f"Contexte : ? / {ctx_max} tokens")
        self._temp_label.setText(f"Température : {details.temperature}")
        self._rep_pen_label.setText(f"Repeat penalty : {details.repeat_penalty}")

        pred = "illimité" if details.num_predict == -1 else str(details.num_predict)
        self._max_tokens_label.setText(f"Réponse max : {pred} tokens")
        self._top_p_label.setText(f"Top-P : {details.top_p}")
        self._top_k_label.setText(f"Top-K : {details.top_k}")

    # ── Actions ─────────────────────────────────────────────────

    def _on_restart_kv_cache(self) -> None:
        asyncio.ensure_future(self._restart_kv_cache())

    async def _restart_kv_cache(self) -> None:
        cache_type = self._kv_cache_combo.currentText()
        self._kv_restart_btn.setEnabled(False)
        self._kv_restart_btn.setText("⏳ Redémarrage...")
        self._status.setText(f"Redémarrage d'Ollama avec KV cache={cache_type}...")
        self._status.setStyleSheet("color: orange;")

        try:
            ok, msg = await restart_ollama_with_kv_cache(cache_type)
            self._status.setText(msg)
            self._status.setStyleSheet("color: green;" if ok else "color: red;")
        except Exception as e:
            self._status.setText(f"❌ Erreur: {e}")
            self._status.setStyleSheet("color: red;")
        finally:
            self._kv_restart_btn.setEnabled(True)
            self._kv_restart_btn.setText("🔄 Redémarrer")
            # Forcer un refresh après 5s (le temps qu'Ollama se relance)
            await asyncio.sleep(5)
            self._refresh()

    def _on_stop_ollama(self) -> None:
        asyncio.ensure_future(self._stop_ollama())

    async def _stop_ollama(self) -> None:
        self._stop_ollama_btn.setEnabled(False)
        self._stop_ollama_btn.setText("⏳ Arrêt...")
        try:
            await self.ollama.stop_all()
            self._refresh()
        except Exception as e:
            self._status.setText(f"Erreur stop: {e}")
            self._status.setStyleSheet("color: red;")
        finally:
            self._stop_ollama_btn.setEnabled(True)
            self._stop_ollama_btn.setText("🛑 Stop Ollama")

    def _on_free_comfy(self) -> None:
        asyncio.ensure_future(self._free_comfy())

    async def _free_comfy(self) -> None:
        self._free_comfy_btn.setEnabled(False)
        self._free_comfy_btn.setText("⏳ Déchargement...")
        try:
            ok = await self.comfy.free_memory()
            if ok:
                self._status.setText("✅ ComfyUI : modèles déchargés")
                self._status.setStyleSheet("color: green;")
            else:
                self._status.setText("⚠️ ComfyUI : échec déchargement")
                self._status.setStyleSheet("color: orange;")
        except Exception as e:
            self._status.setText(f"Erreur ComfyUI: {e}")
            self._status.setStyleSheet("color: red;")
        finally:
            self._free_comfy_btn.setEnabled(True)
            self._free_comfy_btn.setText("🗑️ Free ComfyUI")
