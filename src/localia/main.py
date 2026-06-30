"""Point d'entrée de LocalIa."""

from __future__ import annotations

import asyncio
import signal
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

from localia.ui.main_window import MainWindow


def main() -> None:
    # Créer la loop asyncio AVANT QApplication (Python 3.14 l'exige)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    app = QApplication(sys.argv)
    app.setApplicationName("LocalIa")
    app.setOrganizationName("LocalIa")

    # Pompe asyncio toutes les 10ms pour intégrer les deux event loops
    def _pump_asyncio() -> None:
        loop.call_soon(loop.stop)
        loop.run_forever()

    pump_timer = QTimer()
    pump_timer.timeout.connect(_pump_asyncio)
    pump_timer.start(10)

    # Fermer proprement avec Ctrl+C
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    window = MainWindow()
    window.show()

    exit_code = app.exec()

    # Nettoyage
    loop.call_soon(loop.stop)
    loop.run_forever()
    loop.close()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
