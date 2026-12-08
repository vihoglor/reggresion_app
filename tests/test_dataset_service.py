from pathlib import Path
import tempfile
import unittest

import pandas as pd

from database.db import Database
from services.dataset_service import DatasetService


class DatasetImportTests(unittest.TestCase):
    def test_import_csv_persists_dataset_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "category": ["a", "b", None]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            result = DatasetService(db, root).import_file(source)
            self.assertEqual(result.row_count, 3)
            self.assertEqual(result.column_count, 2)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM Observation")["n"], 3)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM Feature")["n"], 2)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM FeatureStats")["n"], 2)


    def test_confirmed_operation_creates_new_version_and_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, None], "category": ["a", "b", "c"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            feature = db.fetchone(
                "SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column=?",
                (imported.dataset_id, "price"),
            )
            task_id = service.create_or_get_task(
                imported.dataset_id, int(feature["feature_id"]), "sample", "price"
            )
            processed = imported.dataframe.copy()
            processed["price"] = processed["price"].fillna(processed["price"].median())
            result = service.save_processed_version(
                task_id=task_id,
                input_version_id=imported.version_id,
                dataframe=processed,
                operation_type="Обработка пропусков",
                feature_id=int(feature["feature_id"]),
                method="Заполнение медианой",
                parameters={"columns": ["price"]},
                result_text="Заполнено одно значение.",
            )
            self.assertTrue(Path(result.file_path).exists())
            self.assertEqual(result.row_count, 3)
            self.assertEqual(result.missing_count, 0)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM DataVersion")["n"], 2)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM PrepPipeline")["n"], 1)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM PrepStep WHERE applied=1")["n"], 1)
            self.assertEqual(db.fetchall("PRAGMA foreign_key_check"), [])
            self.assertEqual(db.fetchone(
                "SELECT COUNT(*) AS n FROM Observation WHERE version_id=?", (imported.version_id,)
            )["n"], 3)
            restored = pd.read_pickle(result.file_path)
            self.assertEqual(restored["price"].isna().sum(), 0)
            history = service.list_versions(task_id)
            self.assertEqual(len(history), 2)
            self.assertEqual(history[1]["version_id"], result.version_id)
            loaded_frame, loaded_name = service.load_version_dataframe(task_id, result.version_id)
            self.assertEqual(loaded_name, result.version_name)
            self.assertEqual(loaded_frame["price"].isna().sum(), 0)
            original_frame, original_name = service.load_version_dataframe(task_id, imported.version_id)
            self.assertEqual(original_name, "Исходная версия")
            self.assertEqual(original_frame["price"].isna().sum(), 1)


    def test_appending_encoded_features_creates_feature_metadata_for_new_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "category": ["a", "b", "a"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            target = db.fetchone(
                "SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column=?",
                (imported.dataset_id, "price"),
            )
            task_id = service.create_or_get_task(imported.dataset_id, int(target["feature_id"]), "sample", "price")
            processed = imported.dataframe.copy()
            processed["category__b"] = (processed["category"] == "b").astype("int8")
            result = service.save_processed_version(
                task_id=task_id,
                input_version_id=imported.version_id,
                dataframe=processed,
                operation_type="Кодирование категориального признака",
                feature_id=None,
                method="One-Hot Encoding",
                parameters={"new_columns": ["category__b"]},
                result_text="Добавлен category__b.",
            )
            self.assertEqual(result.dataframe.columns.tolist(), ["price", "category", "category__b"])
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM Feature WHERE dataset_id=?", (imported.dataset_id,))["n"], 3)
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM FeatureStats WHERE version_id=?", (result.version_id,))["n"], 3)
            self.assertIn("category__b", service.list_feature_ids(task_id))
            restored, _ = service.load_version_dataframe(task_id, result.version_id)
            self.assertEqual(restored["category__b"].tolist(), [0, 1, 0])

    def test_scaling_plan_is_saved_as_pending_without_creating_data_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "quantity": [1.0, 2.0, 3.0]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            target = db.fetchone(
                "SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column=?",
                (imported.dataset_id, "price"),
            )
            task_id = service.create_or_get_task(imported.dataset_id, int(target["feature_id"]), "sample", "price")
            step_id = service.save_preprocessing_plan(
                task_id, imported.version_id, "StandardScaler", ["quantity"], {"preview_rows": 100}
            )
            pending = service.list_pending_preprocessing_steps(task_id, imported.version_id)
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["step_id"], step_id)
            self.assertEqual(pending[0]["parameters"]["fit_scope"], "train_only")
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM DataVersion")["n"], 1)
            self.assertEqual(len(service.list_versions(task_id)), 1)
            service.mark_preprocessing_steps_applied([step_id])
            self.assertEqual(service.list_pending_preprocessing_steps(task_id, imported.version_id), [])


    def test_scaling_plan_rejects_categorical_feature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "category": ["a", "b", "c"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            target = db.fetchone(
                "SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column=?",
                (imported.dataset_id, "price"),
            )
            task_id = service.create_or_get_task(imported.dataset_id, int(target["feature_id"]), "sample", "price")
            with self.assertRaisesRegex(ValueError, "только для числовых факторов"):
                service.save_preprocessing_plan(task_id, imported.version_id, "StandardScaler", ["category"])

    def test_eda_results_are_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "category": ["a", "b", "c"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            feature = db.fetchone(
                "SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column=?",
                (imported.dataset_id, "price"),
            )
            task_id = service.create_or_get_task(
                imported.dataset_id, int(feature["feature_id"]), "sample", "price"
            )
            result_id = service.save_eda_result(
                task_id=task_id,
                version_id=imported.version_id,
                analysis_type="Корреляционный анализ",
                method_parameters={"method": "pearson"},
                feature_id=int(feature["feature_id"]),
                conclusion="Проверка выполнена.",
            )
            self.assertGreater(result_id, 0)
            saved = db.fetchone("SELECT analysis_type, method_parameters FROM EDAResult WHERE eda_result_id=?", (result_id,))
            self.assertEqual(saved["analysis_type"], "Корреляционный анализ")
            self.assertIn('"method": "pearson"', saved["method_parameters"])


    def test_import_supports_100_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "wide.csv"
            frame = pd.DataFrame({f"x{i}": [i, i + 1] for i in range(100)})
            frame.to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            result = DatasetService(db, root).import_file(source)
            self.assertEqual(result.column_count, 100)
            observation = db.fetchone("SELECT factor_100 FROM Observation WHERE version_id=? ORDER BY observation_id LIMIT 1", (result.version_id,))
            self.assertEqual(observation["factor_100"], 99)

    def test_encoding_can_remove_source_and_keeps_stable_observation_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0], "category": ["a", "b", "a"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            target = db.fetchone("SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column='price'", (imported.dataset_id,))
            task_id = service.create_or_get_task(imported.dataset_id, int(target["feature_id"]), "sample", "price")
            processed = pd.DataFrame({"price": imported.dataframe["price"], "category__bin_1": [0, 1, 0]})
            result = service.save_processed_version(
                task_id, imported.version_id, processed, "Кодирование", None,
                "Binary Encoding", {"source_column_removed": True}, "Исходный category заменён."
            )
            active = service.list_feature_ids(task_id, result.version_id)
            self.assertEqual(set(active), {"price", "category__bin_1"})
            self.assertNotIn("category", active)
            row = db.fetchone("SELECT factor_1, factor_2, factor_3 FROM Observation WHERE version_id=? ORDER BY observation_id LIMIT 1", (result.version_id,))
            self.assertEqual(row["factor_1"], 10.0)
            self.assertIsNone(row["factor_2"])
            self.assertEqual(row["factor_3"], 0)
            self.assertEqual(db.fetchall("PRAGMA foreign_key_check"), [])

    def test_target_encoding_plan_is_pending_and_train_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "sample.csv"
            pd.DataFrame({"price": [10.0, 12.0, 15.0, 20.0], "category": ["a", "b", "a", "c"]}).to_csv(source, index=False)
            db = Database(root / "data" / "test.db")
            db.initialize()
            service = DatasetService(db, root)
            imported = service.import_file(source)
            target = db.fetchone("SELECT feature_id FROM Feature WHERE dataset_id=? AND source_column='price'", (imported.dataset_id,))
            task_id = service.create_or_get_task(imported.dataset_id, int(target["feature_id"]), "sample", "price")
            step_id = service.save_preprocessing_plan(
                task_id, imported.version_id, "TargetEncoder", ["category"],
                {"target_column": "price", "smoothing": 10.0, "min_samples_leaf": 20, "n_splits": 5, "drop_source": True}
            )
            pending = service.list_pending_preprocessing_steps(task_id, imported.version_id)
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0]["step_id"], step_id)
            self.assertEqual(pending[0]["parameters"]["fit_scope"], "train_only_oof")
            self.assertEqual(pending[0]["method"], "TargetEncoder")
            self.assertEqual(db.fetchone("SELECT COUNT(*) AS n FROM DataVersion")["n"], 1)


if __name__ == "__main__":
    unittest.main()
