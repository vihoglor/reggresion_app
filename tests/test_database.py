from pathlib import Path
import tempfile
import unittest

from database.db import Database


class DatabaseTests(unittest.TestCase):
    def test_schema_initializes_with_22_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            db.initialize()
            rows = db.fetchall("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            self.assertEqual(len(rows), 22)
            self.assertEqual(db.fetchone("PRAGMA foreign_keys")[0], 1)

    def test_observation_has_40_factors(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            db.initialize()
            cols = db.fetchall("PRAGMA table_info(Observation)")
            factor_cols = [row["name"] for row in cols if row["name"].startswith("factor_")]
            self.assertEqual(len(factor_cols), 40)


if __name__ == "__main__":
    unittest.main()
