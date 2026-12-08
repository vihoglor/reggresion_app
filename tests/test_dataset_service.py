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


if __name__ == "__main__":
    unittest.main()
