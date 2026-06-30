"""Fenêtre principale avec onglets Dashboard / Modelfile Editor."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QMainWindow,
    QTabWidget,
    QWidget,
    QVBoxLayout,
)

from .dashboard import Dashboard
from .modelfile_editor import ModelfileEditor
from .model_manager import ModelManager
from .tray import TrayManager


class MainWindow(QMainWindow):
    """Fenêtre principale de LocalIa."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("LocalIa — Monitoring Ollama & ComfyUI")
        self.resize(640, 750)
        self.setMinimumSize(540, 560)

        self._setup_ui()
        self._apply_dark_theme()

        # System tray
        self._tray = TrayManager(self)

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tabs = QTabWidget()
        self._dashboard = Dashboard(self)
        self._editor = ModelfileEditor(self)
        self._manager = ModelManager(self)

        self._tabs.addTab(self._dashboard, "📊 Dashboard")
        self._tabs.addTab(self._editor, "🛠️ Créer un modèle")
        self._tabs.addTab(self._manager, "🗑️ Modèles")

        layout.addWidget(self._tabs)

    def _apply_dark_theme(self) -> None:
        """Applique un thème sombre style VSCode/One Dark Pro."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e2e;
            }
            QWidget {
                background-color: #1e1e2e;
                color: #cdd6f4;
                font-family: "Segoe UI", "Ubuntu", sans-serif;
                font-size: 13px;
            }
            QGroupBox {
                border: 1px solid #45475a;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 14px;
                font-weight: bold;
                color: #cdd6f4;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 6px;
                color: #89b4fa;
            }
            QLabel {
                color: #cdd6f4;
                background: transparent;
            }
            QPushButton {
                background-color: #45475a;
                color: #cdd6f4;
                border: 1px solid #585b70;
                border-radius: 4px;
                padding: 6px 14px;
            }
            QPushButton:hover {
                background-color: #585b70;
            }
            QPushButton:pressed {
                background-color: #6c7086;
            }
            QPushButton:disabled {
                background-color: #313244;
                color: #6c7086;
            }
            QTabWidget::pane {
                border: 1px solid #45475a;
                background-color: #1e1e2e;
            }
            QTabBar::tab {
                background-color: #313244;
                color: #a6adc8;
                border: 1px solid #45475a;
                border-bottom: none;
                padding: 8px 20px;
                margin-right: 2px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background-color: #1e1e2e;
                color: #89b4fa;
                border-bottom: 2px solid #89b4fa;
            }
            QTabBar::tab:hover:!selected {
                background-color: #45475a;
            }
            QComboBox {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #585b70;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #313244;
                color: #cdd6f4;
                selection-background-color: #45475a;
            }
            QLineEdit, QPlainTextEdit {
                background-color: #313244;
                color: #cdd6f4;
                border: 1px solid #585b70;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QSlider::groove:horizontal {
                border: 1px solid #45475a;
                height: 6px;
                background: #313244;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #89b4fa;
                border: none;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::sub-page:horizontal {
                background: #89b4fa;
                border-radius: 3px;
            }
            QProgressBar {
                background-color: #313244;
                border: 1px solid #45475a;
                border-radius: 4px;
                text-align: center;
                color: #cdd6f4;
            }
            QProgressBar::chunk {
                background-color: #a6e3a1;
                border-radius: 3px;
            }
        """)

    def closeEvent(self, event) -> None:
        """Cache la fenêtre au lieu de fermer (géré par le tray)."""
        if self._tray.is_visible():
            self.hide()
            event.ignore()
        else:
            event.accept()
