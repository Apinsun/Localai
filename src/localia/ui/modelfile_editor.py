"""Éditeur de Modelfile interactif avec sliders + champs numériques + build."""

from __future__ import annotations

import asyncio
import tempfile
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QMessageBox,
)

from ..api.ollama import OllamaClient, ModelDetails
from ..api.gpu import fmt_bytes
from ..api.estimator import estimate_total_vram, parse_model_arch, estimate_kv_cache

if TYPE_CHECKING:
    from .main_window import MainWindow


class ModelfileEditor(QWidget):
    """Formulaire interactif de création de Modelfile."""

    def __init__(self, parent: MainWindow | None = None) -> None:
        super().__init__(parent)
        self._main_win: MainWindow = parent  # type: ignore[assignment]
        self.ollama = OllamaClient()
        self._models: list[str] = []
        self._model_sizes: dict[str, int] = {}  # nom → taille en octets
        self._model_archs: dict[str, dict] = {}  # nom → specs architecture
        self._setup_ui()
        asyncio.ensure_future(self._load_models())

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # ── Modèle de base ─────────────────────────────────────
        base_group = QGroupBox("1. Modèle de base")
        base_layout = QHBoxLayout(base_group)
        base_layout.addWidget(QLabel("FROM :"))
        self._base_combo = QComboBox()
        self._base_combo.setEditable(False)
        self._base_combo.setMinimumWidth(250)
        self._base_combo.currentTextChanged.connect(self._on_base_changed)
        base_layout.addWidget(self._base_combo)
        base_layout.addStretch()
        layout.addWidget(base_group)

        # ── Paramètres ─────────────────────────────────────────
        params_group = QGroupBox("2. Paramètres")
        params_layout = QVBoxLayout(params_group)

        self._sliders: dict[str, tuple[QLabel, QSlider, QSpinBox | QDoubleSpinBox, float]] = {}

        def _add_slider(name: str, key: str, min_v: float, max_v: float,
                        default: float, step: float = 0.1, is_int: bool = False) -> None:
            row = QHBoxLayout()
            label = QLabel(f"{name} :")
            label.setFixedWidth(140)
            row.addWidget(label)

            s = QSlider(Qt.Orientation.Horizontal)
            s.setMinimum(int(min_v / step))
            s.setMaximum(int(max_v / step))
            s.setValue(int(default / step))
            s.setTickPosition(QSlider.TickPosition.TicksBelow)
            s.setTickInterval(int((max_v - min_v) / step / 10))
            row.addWidget(s, 1)

            if is_int:
                sb = QSpinBox()
                sb.setMinimum(int(min_v))
                sb.setMaximum(int(max_v))
                sb.setValue(int(default))
                sb.setSingleStep(max(1, int(step)))
                sb.setFixedWidth(90)
                sb.setKeyboardTracking(False)  # arrondir à la validation, pas à chaque frappe

                def _round_spinbox(v: int, sb=sb, st=int(step)) -> None:
                    """Arrondit au multiple le plus proche."""
                    rounded = int(round(v / st) * st)
                    rounded = max(sb.minimum(), min(sb.maximum(), rounded))
                    if rounded != v:
                        sb.blockSignals(True)
                        sb.setValue(rounded)
                        sb.blockSignals(False)

                sb.valueChanged.connect(_round_spinbox)

                def _sync_sb_from_s(v: int, sb=sb, st=step) -> None:
                    sb.blockSignals(True)
                    sb.setValue(round(v * st) if st >= 1 else round(v * st, 2))
                    sb.blockSignals(False)
                    self._update_preview()

                s.valueChanged.connect(_sync_sb_from_s)
                sb.valueChanged.connect(lambda v, sl=s, st=step: sl.setValue(round(v / st)))
            else:
                sb = QDoubleSpinBox()
                sb.setMinimum(min_v)
                sb.setMaximum(max_v)
                sb.setValue(default)
                sb.setSingleStep(step)
                sb.setDecimals(2)
                sb.setFixedWidth(90)

                def _sync_dsb_from_s(v: int, dsb=sb, st=step) -> None:
                    dsb.blockSignals(True)
                    dsb.setValue(round(v * st, 2))
                    dsb.blockSignals(False)
                    self._update_preview()

                s.valueChanged.connect(_sync_dsb_from_s)
                sb.valueChanged.connect(lambda v, sl=s, st=step: sl.setValue(round(v / st)))

            sb.valueChanged.connect(lambda: self._update_preview())
            row.addWidget(sb)

            params_layout.addLayout(row)
            self._sliders[key] = (label, s, sb, step)

        _add_slider("Température", "temperature", 0.0, 2.0, 0.7)
        _add_slider("Contexte (num_ctx)", "num_ctx", 512, 262144, 4096, step=256, is_int=True)
        _add_slider("Repeat Penalty", "repeat_penalty", 0.0, 2.0, 1.1)
        _add_slider("Top-K", "top_k", 1, 200, 40, step=1, is_int=True)
        _add_slider("Top-P", "top_p", 0.0, 1.0, 0.9)
        _add_slider("Max tokens (num_predict)", "num_predict", -1, 32768, 2048, step=256, is_int=True)

        layout.addWidget(params_group)

        # ── Options avancées ──────────────────────────────────
        adv_group = QGroupBox("⚙️ Options avancées")
        adv_layout = QVBoxLayout(adv_group)

        # Cache type
        cache_row = QHBoxLayout()
        cache_row.addWidget(QLabel("KV Cache type :"))
        self._cache_combo = QComboBox()
        self._cache_combo.addItems(["q4_0", "q8_0", "f16"])
        self._cache_combo.setCurrentText("q8_0")
        self._cache_combo.setToolTip("Variable d'environnement OLLAMA_KV_CACHE_TYPE.\nLancer ollama avec: OLLAMA_KV_CACHE_TYPE=q4_0 ollama serve")
        self._cache_combo.currentTextChanged.connect(lambda: self._update_preview())
        cache_row.addWidget(self._cache_combo)
        cache_row.addWidget(QLabel(" ⚠️ env var, pas dans le Modelfile"))
        cache_row.addStretch()
        adv_layout.addLayout(cache_row)

        # Num GPU
        gpu_row = QHBoxLayout()
        gpu_row.addWidget(QLabel("num_gpu (couches GPU) :"))
        self._num_gpu_spin = QSpinBox()
        self._num_gpu_spin.setMinimum(-1)
        self._num_gpu_spin.setMaximum(999)
        self._num_gpu_spin.setValue(-1)
        self._num_gpu_spin.setSpecialValueText("auto")
        self._num_gpu_spin.setFixedWidth(90)
        self._num_gpu_spin.valueChanged.connect(lambda: self._update_preview())
        gpu_row.addWidget(self._num_gpu_spin)
        gpu_row.addWidget(QLabel("(-1 = auto, 999 = tout GPU)"))
        gpu_row.addStretch()
        adv_layout.addLayout(gpu_row)

        layout.addWidget(adv_group)

        # ── Estimation VRAM ───────────────────────────────────
        est_group = QGroupBox("📐 Estimation VRAM")
        est_layout = QVBoxLayout(est_group)
        self._vram_est_label = QLabel("Sélectionne un modèle de base pour l'estimation...")
        self._vram_est_label.setFont(QFont("", 11))
        self._vram_est_label.setWordWrap(True)
        est_layout.addWidget(self._vram_est_label)
        layout.addWidget(est_group)

        # ── System Prompt ──────────────────────────────────────
        sys_group = QGroupBox("3. System Prompt (optionnel)")
        sys_layout = QVBoxLayout(sys_group)
        self._system_edit = QPlainTextEdit()
        self._system_edit.setPlaceholderText("System prompt (laisser vide pour ne pas inclure)...")
        self._system_edit.setMaximumHeight(100)
        self._system_edit.textChanged.connect(lambda: self._update_preview())
        sys_layout.addWidget(self._system_edit)
        layout.addWidget(sys_group)

        # ── Nom du modèle ──────────────────────────────────────
        name_group = QGroupBox("4. Nom du nouveau modèle")
        name_layout = QHBoxLayout(name_group)
        name_layout.addWidget(QLabel("Nom :"))
        self._name_edit = QLineEdit("mon-modele-custom")
        self._name_edit.textChanged.connect(lambda: self._update_preview())
        name_layout.addWidget(self._name_edit)
        layout.addWidget(name_group)

        # ── Aperçu Modelfile ───────────────────────────────────
        preview_group = QGroupBox("5. Aperçu du Modelfile")
        preview_layout = QVBoxLayout(preview_group)
        self._preview = QPlainTextEdit()
        self._preview.setReadOnly(True)
        self._preview.setFont(QFont("monospace", 9))
        self._preview.setMaximumHeight(180)
        preview_layout.addWidget(self._preview)
        layout.addWidget(preview_group)

        # ── Bouton Build ───────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self._edit_existing_btn = QPushButton("📝 Charger existant")
        self._edit_existing_btn.clicked.connect(self._on_load_existing)
        btn_layout.addWidget(self._edit_existing_btn)

        self._build_btn = QPushButton("🔨 Build & Create")
        self._build_btn.setStyleSheet(
            "QPushButton { padding: 8px 24px; font-size: 14px; font-weight: bold; }"
        )
        self._build_btn.clicked.connect(self._on_build)
        btn_layout.addWidget(self._build_btn)

        btn_layout.addStretch()
        layout.addLayout(btn_layout)

        layout.addStretch()

    # ── Chargement des modèles ─────────────────────────────────

    def _on_load_existing(self) -> None:
        """Ouvre une popup pour choisir un modèle existant et charge ses paramètres."""
        from PyQt6.QtWidgets import QInputDialog
        if not self._models:
            QMessageBox.warning(self, "Info", "Aucun modèle trouvé.")
            return
        name, ok = QInputDialog.getItem(
            self, "Charger un modèle existant",
            "Modèle :", self._models, 0, False
        )
        if ok and name:
            asyncio.ensure_future(self._load_existing(name))

    async def _load_existing(self, name: str) -> None:
        """Charge les paramètres d'un modèle existant."""
        import re
        try:
            data = await self.ollama.show_model_raw(name)
            params = ModelDetails._parse_parameters(data.get("parameters", ""))
            modelfile = data.get("modelfile", "")

            # Remplir le nom
            self._name_edit.setText(name)

            # Remplir le modèle de base via parent_model (beaucoup plus fiable)
            parent = data.get("details", {}).get("parent_model", "")
            if parent:
                # Chercher un match exact
                idx = self._base_combo.findText(parent)
                if idx >= 0:
                    self._base_combo.setCurrentIndex(idx)
                else:
                    # Chercher par mots-clés dans le parent (ex: "gemma-4-31B")
                    parent_lower = parent.lower()
                    for i in range(self._base_combo.count()):
                        item = self._base_combo.itemText(i).lower()
                        # Vérifier si le nom du modèle de base est contenu dans parent
                        if any(kw in parent_lower and kw in item for kw in ["gemma", "qwen", "llama", "mistral", "phi", "deepseek"]):
                            self._base_combo.setCurrentIndex(i)
                            break

            # Remplir le system prompt
            sys_m = re.search(r'SYSTEM\s+"""(.*?)"""', modelfile, re.DOTALL)
            if sys_m:
                self._system_edit.setPlainText(sys_m.group(1).strip())
            else:
                self._system_edit.clear()

            # Remplir les sliders
            slider_map = {
                "temperature": ("temperature", 0.7),
                "num_ctx": ("num_ctx", 4096),
                "repeat_penalty": ("repeat_penalty", 1.1),
                "top_k": ("top_k", 40),
                "top_p": ("top_p", 0.9),
                "num_predict": ("num_predict", 2048),
            }
            for key, (slider_key, default) in slider_map.items():
                val = params.get(key, default)
                if slider_key in self._sliders:
                    _, slider, spinbox, step = self._sliders[slider_key]
                    s_val = round(val / step)  # round() évite le bug int(6.999...) = 6
                    slider.blockSignals(True)
                    spinbox.blockSignals(True)
                    slider.setValue(s_val)
                    spinbox.setValue(int(val) if isinstance(spinbox, QSpinBox) else float(val))
                    slider.blockSignals(False)
                    spinbox.blockSignals(False)

            # Num GPU
            ngpu = params.get("num_gpu", -1)
            self._num_gpu_spin.setValue(int(ngpu) if ngpu else -1)

            # Cache type (pas dans le modelfile, on garde la sélection actuelle)

            self._update_preview()
            self._status_label = getattr(self, '_status_label', None)

        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Impossible de charger {name} : {e}")

    def _on_base_changed(self, name: str) -> None:
        self._update_preview()
        if name:
            asyncio.ensure_future(self._load_base_specs(name))

    async def _load_models(self) -> None:
        try:
            models = await self.ollama.list_models()
            self._models = [m.name for m in models]
            self._model_sizes = {m.name: m.size for m in models}
            self._base_combo.clear()
            self._base_combo.addItems(self._models)
            self._update_preview()
            # Charger les specs du premier modèle pour l'estimation
            if self._models:
                await self._load_base_specs(self._models[0])
        except Exception:
            self._models = []

    async def _load_base_specs(self, name: str) -> None:
        """Charge l'architecture du modèle de base pour l'estimation VRAM."""
        if name in self._model_archs:
            self._update_preview()
            return
        try:
            data = await self.ollama._post("/api/show", {"name": name})
            model_info = data.get("model_info", {})
            arch = parse_model_arch(model_info)
            self._model_archs[name] = arch
        except Exception:
            self._model_archs[name] = {}
        self._update_preview()

    # ── Prévisualisation ───────────────────────────────────────

    def _get_slider_value(self, key: str) -> float:
        _, slider, _, step = self._sliders[key]
        return slider.value() * step

    def _generate_modelfile(self) -> str:
        base = self._base_combo.currentText() or "llama3.2:3b"
        name = self._name_edit.text().strip() or "mon-modele-custom"
        system = self._system_edit.toPlainText().strip()

        temp = self._get_slider_value("temperature")
        ctx = int(self._get_slider_value("num_ctx"))
        rp = self._get_slider_value("repeat_penalty")
        tk = int(self._get_slider_value("top_k"))
        tp = self._get_slider_value("top_p")
        np_ = int(self._get_slider_value("num_predict"))
        cache_type = self._cache_combo.currentText()
        num_gpu = self._num_gpu_spin.value()

        lines = [f"# Modelfile généré par LocalIa", f"FROM {base}"]
        if system:
            escaped = system.replace("\n", "\n# ").replace('"""', '\\"\\"\\"')
            lines.append(f'SYSTEM """{escaped}"""')
        lines.append(f"PARAMETER temperature {temp:.1f}")
        lines.append(f"PARAMETER num_ctx {ctx}")
        lines.append(f"PARAMETER repeat_penalty {rp:.1f}")
        lines.append(f"PARAMETER top_k {tk}")
        lines.append(f"PARAMETER top_p {tp:.1f}")
        if np_ >= 0:
            lines.append(f"PARAMETER num_predict {np_}")
        if num_gpu >= 0:
            lines.append(f"PARAMETER num_gpu {num_gpu}")
        if cache_type != "q8_0":
            lines.append(f"# KV Cache : lancer Ollama avec OLLAMA_KV_CACHE_TYPE={cache_type}")

        return "\n".join(lines)

    def _update_preview(self) -> None:
        self._preview.setPlainText(self._generate_modelfile())
        self._update_estimate()

    def _update_estimate(self) -> None:
        """Calcule et affiche l'estimation VRAM."""
        base = self._base_combo.currentText()
        if not base or base not in self._model_sizes:
            self._vram_est_label.setText("Sélectionne un modèle de base pour l'estimation...")
            return

        model_size = self._model_sizes.get(base, 0)
        ctx = int(self._get_slider_value("num_ctx"))
        cache_type = self._cache_combo.currentText()
        arch = self._model_archs.get(base, {})

        if model_size == 0:
            self._vram_est_label.setText("Taille du modèle inconnue...")
            return

        total = estimate_total_vram(model_size, ctx, cache_type, arch)

        kv_only = estimate_kv_cache(
            num_ctx=ctx,
            cache_type=cache_type,
            block_count=arch.get("block_count", 32),
            head_count_kv=arch.get("head_count_kv", 8),
            key_length=arch.get("key_length", 256),
            value_length=arch.get("value_length", 256),
            full_attention_interval=arch.get("full_attention_interval", 1),
        )

        lines = [
            f"💾 Modèle : {fmt_bytes(model_size)}",
            f"🗂️ KV cache ({cache_type}, {ctx} tokens) : {fmt_bytes(kv_only)}",
            f"📦 Total estimé : {fmt_bytes(total)}",
        ]

        # Comparaison avec GPU
        if hasattr(self, '_main_win') and self._main_win:
            # On pourrait récupérer la VRAM GPU depuis le dashboard, mais c'est couplé
            pass

        self._vram_est_label.setText("\n".join(lines))

    # ── Build ──────────────────────────────────────────────────

    def _on_build(self) -> None:
        asyncio.ensure_future(self._build())

    async def _build(self) -> None:
        name = self._name_edit.text().strip() or "mon-modele-custom"
        modelfile = self._generate_modelfile()

        self._build_btn.setEnabled(False)
        self._build_btn.setText("⏳ Build en cours...")

        try:
            import subprocess
            import sys

            # Écrire le Modelfile dans un fichier temporaire
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".modelfile", delete=False, encoding="utf-8"
            ) as f:
                f.write(modelfile)
                tmp_path = f.name

            # Lancer ollama create
            proc = await asyncio.create_subprocess_exec(
                "ollama", "create", name, "-f", tmp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()

            if proc.returncode == 0:
                QMessageBox.information(
                    self, "Succès",
                    f"Modèle '{name}' créé avec succès !\n\n"
                    f"Tu peux maintenant l'utiliser : ollama run {name}"
                )
                # Rafraîchir la liste des modèles
                await self._load_models()
            else:
                err = stderr.decode() or stdout.decode()
                QMessageBox.critical(
                    self, "Erreur",
                    f"Échec de la création du modèle '{name}' :\n\n{err}"
                )

        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Exception : {e}")
        finally:
            self._build_btn.setEnabled(True)
            self._build_btn.setText("🔨 Build & Create")
