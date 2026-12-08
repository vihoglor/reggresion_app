from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from services.dataset_service import DatasetService, DatasetImportResult, ProcessedVersionResult
import pandas as pd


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
            result: DatasetImportResult = self.service.import_file(self.path)
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class VersionSaveWorker(QThread):
    succeeded = Signal(object)
    failed = Signal(str)
    status = Signal(str)

    def __init__(
        self,
        service: DatasetService,
        task_id: int,
        input_version_id: int,
        dataframe: pd.DataFrame,
        operation_type: str,
        feature_id: int | None,
        method: str,
        parameters: dict,
        result_text: str,
    ):
        super().__init__()
        self.service = service
        self.task_id = task_id
        self.input_version_id = input_version_id
        self.dataframe = dataframe
        self.operation_type = operation_type
        self.feature_id = feature_id
        self.method = method
        self.parameters = parameters
        self.result_text = result_text

    def run(self):
        try:
            self.status.emit("Сохранение новой версии данных и истории операции…")
            result: ProcessedVersionResult = self.service.save_processed_version(
                task_id=self.task_id,
                input_version_id=self.input_version_id,
                dataframe=self.dataframe,
                operation_type=self.operation_type,
                feature_id=self.feature_id,
                method=self.method,
                parameters=self.parameters,
                result_text=self.result_text,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
