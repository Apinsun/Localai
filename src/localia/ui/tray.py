"""Gestion du system tray."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtGui import QAction, QIcon
from PyQt6.QtWidgets import QSystemTrayIcon, QMenu

if TYPE_CHECKING:
    from .main_window import MainWindow


class TrayManager:
    """Icône dans la barre système avec menu contextuel."""

    def __init__(self, window: MainWindow) -> None:
        self._window = window
        self._tray = QSystemTrayIcon(window)
        self._tray.setToolTip("LocalIa — Monitoring Ollama & ComfyUI")

        # Icône (on utilise une icône intégrée de Qt)
        self._tray.setIcon(window.style().standardIcon(
            window.style().StandardPixmap.SP_ComputerIcon
        ))

        # Menu contextuel
        menu = QMenu()
        show_action = QAction("📊 Afficher", window)
        show_action.triggered.connect(self._show_window)
        menu.addAction(show_action)

        menu.addSeparator()

        quit_action = QAction("❌ Quitter", window)
        quit_action.triggered.connect(self._quit)
        menu.addAction(quit_action)

        self._tray.setContextMenu(menu)

        # Double-clic → afficher
        self._tray.activated.connect(self._on_activated)

        self._tray.show()

    def is_visible(self) -> bool:
        return self._tray.isVisible()

    def _show_window(self) -> None:
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._show_window()

    def _quit(self) -> None:
        self._tray.hide()
        from PyQt6.QtWidgets import QApplication
        QApplication.instance().quit()
