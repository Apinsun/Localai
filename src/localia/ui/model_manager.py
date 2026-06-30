"""Gestionnaire de modèles : arborescence, dépendances, suppression."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QBrush, QColor
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
    QMessageBox,
    QAbstractItemView,
)

from ..api.ollama import OllamaClient
from ..api.gpu import fmt_bytes

if TYPE_CHECKING:
    from .main_window import MainWindow


class ModelManager(QWidget):
    """Arborescence des modèles, dépendances, suppression."""

    def __init__(self, parent: MainWindow | None = None) -> None:
        super().__init__(parent)
        self.ollama = OllamaClient()
        self._model_parents: dict[str, str] = {}  # enfant → parent
        self._model_children: dict[str, list[str]] = {}  # parent → [enfants]
        self._model_sizes: dict[str, int] = {}  # nom → taille
        self._setup_ui()
        asyncio.ensure_future(self._load())

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # ── Arborescence ──────────────────────────────────────
        tree_group = QGroupBox("📦 Modèles installés")
        tree_layout = QVBoxLayout(tree_group)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["Modèle", "Taille"])
        self._tree.setColumnWidth(0, 380)
        self._tree.setColumnWidth(1, 100)
        self._tree.setAlternatingRowColors(True)
        self._tree.setRootIsDecorated(True)
        self._tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._tree.setFont(QFont("", 10))
        header = self._tree.header()
        if header:
            header.setStretchLastSection(False)
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        tree_layout.addWidget(self._tree)

        layout.addWidget(tree_group)

        # ── Boutons ────────────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)

        analyze_btn = QPushButton("🔍 Analyser dépendances")
        analyze_btn.clicked.connect(lambda: asyncio.ensure_future(self._analyze()))
        btn_layout.addWidget(analyze_btn)

        btn_layout.addStretch()

        self._delete_btn = QPushButton("🗑️ Supprimer")
        self._delete_btn.setStyleSheet(
            "QPushButton { background-color: #d20f39; color: white; font-weight: bold; }"
            "QPushButton:hover { background-color: #e64553; }"
        )
        self._delete_btn.clicked.connect(self._on_delete)
        btn_layout.addWidget(self._delete_btn)

        layout.addLayout(btn_layout)

        # ── Statut ─────────────────────────────────────────────
        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status.setFont(QFont("", 10))
        self._status.setStyleSheet("color: gray; font-style: italic;")
        layout.addWidget(self._status)

    # ── Chargement ─────────────────────────────────────────────

    async def _load(self) -> None:
        try:
            models = await self.ollama.list_models()
            self._model_sizes = {m.name: m.size for m in models}
            self._show_flat_list()
            self._status.setText(
                f"{len(models)} modèles — 'Analyser dépendances' pour voir l'arborescence"
            )
        except Exception as e:
            self._status.setText(f"Erreur : {e}")

    def _show_flat_list(self) -> None:
        """Affiche une liste plate (sans dépendances)."""
        self._tree.clear()
        for name in sorted(self._model_sizes.keys()):
            item = QTreeWidgetItem([name, fmt_bytes(self._model_sizes[name])])
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            self._tree.addTopLevelItem(item)

    async def _analyze(self) -> None:
        """Analyse les dépendances parent/enfant de tous les modèles."""
        self._status.setText("Analyse des dépendances...")
        self._model_parents.clear()
        self._model_children.clear()

        try:
            models = await self.ollama.list_models()
            self._model_sizes = {m.name: m.size for m in models}
            total = len(models)

            for i, m in enumerate(models):
                self._status.setText(f"Analyse {i+1}/{total} : {m.name}")
                try:
                    data = await self.ollama.show_model_raw(m.name)
                    parent = data.get("details", {}).get("parent_model", "")
                    if parent:
                        self._model_parents[m.name] = parent
                        self._model_children.setdefault(parent, []).append(m.name)
                except Exception:
                    pass

            self._show_tree()
            self._status.setText(
                f"{total} modèles — {len(self._model_children)} bases, "
                f"{len(self._model_parents)} dérivés"
            )
        except Exception as e:
            self._status.setText(f"Erreur analyse : {e}")

    def _show_tree(self) -> None:
        """Affiche l'arborescence modèles de base → dérivés."""
        self._tree.clear()

        all_names = set(self._model_sizes.keys())
        children_names = set(self._model_parents.keys())  # ceux qui ont un parent

        # 1. Modèles de base (ceux qui sont parents d'autres modèles)
        base_models = set(self._model_children.keys())

        # 2. Orphelins (ni parent ni enfants)
        orphans = all_names - base_models - children_names

        yellow = QBrush(QColor("#f9e2af"))
        grey = QBrush(QColor("#a6adc8"))

        # Afficher les bases avec leurs enfants
        for base in sorted(base_models):
            size = fmt_bytes(self._model_sizes.get(base, 0))
            base_item = QTreeWidgetItem([f"🔷 {base}", size])
            base_item.setData(0, Qt.ItemDataRole.UserRole, base)
            base_item.setForeground(0, yellow)
            base_item.setFont(0, QFont("", 10, QFont.Weight.Bold))
            self._tree.addTopLevelItem(base_item)

            for child in sorted(self._model_children.get(base, [])):
                child_size = fmt_bytes(self._model_sizes.get(child, 0))
                child_item = QTreeWidgetItem([f"└─ {child}", child_size])
                child_item.setData(0, Qt.ItemDataRole.UserRole, child)
                base_item.addChild(child_item)

        # Afficher les orphelins
        for name in sorted(orphans):
            size = fmt_bytes(self._model_sizes.get(name, 0))
            item = QTreeWidgetItem([f"📄 {name}", size])
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setForeground(0, grey)
            self._tree.addTopLevelItem(item)

    # ── Suppression ────────────────────────────────────────────

    def _on_delete(self) -> None:
        current = self._tree.currentItem()
        if not current:
            QMessageBox.warning(self, "Info", "Sélectionne un modèle à supprimer.")
            return
        name = current.data(0, Qt.ItemDataRole.UserRole)
        asyncio.ensure_future(self._delete_model(name))

    async def _delete_model(self, name: str) -> None:
        children = self._model_children.get(name, [])

        if children:
            child_list = "\n".join(f"  • {c}" for c in children)
            reply = QMessageBox.question(
                self, "Confirmer suppression",
                f"⚠️ '{name}' est la base de :\n{child_list}\n\n"
                f"Ces modèles dérivés sont indépendants et ne seront PAS affectés.\n"
                f"Supprimer quand même ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        else:
            reply = QMessageBox.question(
                self, "Confirmer suppression",
                f"Supprimer '{name}' ?\n\nCette action est irréversible.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        try:
            proc = await asyncio.create_subprocess_exec(
                "ollama", "rm", name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            if proc.returncode == 0:
                self._status.setText(f"✅ '{name}' supprimé")
                await self._load()
            else:
                err = stderr.decode() or stdout.decode()
                QMessageBox.critical(self, "Erreur", f"Échec suppression :\n{err}")
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Exception : {e}")
