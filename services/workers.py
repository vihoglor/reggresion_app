from __future__ import annotations

from pathlib import Path
from PySide6.QtCore import QThread, Signal

from services.dataset_service import DatasetService


class ImportWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, service: DatasetService, path: str):
        super().__init__()
        self.service = service
        self.path = path

    def run(self):
        try:
            self.status.emit("Чтение файла и анализ структуры…")
            result = self.service.import_file(self.path)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
