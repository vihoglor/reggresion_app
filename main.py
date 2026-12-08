from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from database.db import Database
from services.dataset_service import DatasetService
from ui.main_window import MainWindow
from ui.styles import APP_STYLE


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Анализ данных и решение задач регрессии")
    app.setOrganizationName("RegressionLab")
    app.setStyle("Fusion")
    app.setStyleSheet(APP_STYLE)

    try:
        database = Database(PROJECT_ROOT / "data" / "regression_app.db")
        database.initialize()
        service = DatasetService(database, PROJECT_ROOT)
        window = MainWindow(database, service, PROJECT_ROOT)
        window.show()
        return app.exec()
    except Exception as exc:
        QMessageBox.critical(None, "Ошибка запуска", str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
