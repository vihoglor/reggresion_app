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

    def test_observation_has_100_factors(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            db.initialize()
            cols = db.fetchall("PRAGMA table_info(Observation)")
            factor_cols = [row["name"] for row in cols if row["name"].startswith("factor_")]
            self.assertEqual(len(factor_cols), 100)


    def test_legacy_40_factor_database_is_migrated_to_100(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.db"
            import sqlite3
            connection = sqlite3.connect(path)
            connection.executescript("""
                CREATE TABLE Dataset (
                    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL, description TEXT, topic TEXT,
                    source_filename TEXT NOT NULL, source_path TEXT NOT NULL
                );
                CREATE TABLE Feature (
                    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    position INTEGER NOT NULL CHECK(position BETWEEN 1 AND 40),
                    source_column TEXT NOT NULL, display_name TEXT NOT NULL,
                    data_type TEXT NOT NULL, semantic_type TEXT NOT NULL, description TEXT,
                    UNIQUE(dataset_id, position), UNIQUE(feature_id, dataset_id),
                    FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE
                );
                CREATE TABLE DataVersion (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL, version_type TEXT NOT NULL, name TEXT NOT NULL,
                    file_path TEXT NOT NULL, row_count INTEGER NOT NULL DEFAULT 0,
                    feature_count INTEGER NOT NULL DEFAULT 0, numeric_feature_count INTEGER NOT NULL DEFAULT 0,
                    categorical_feature_count INTEGER NOT NULL DEFAULT 0, duplicate_count INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(version_id, dataset_id), FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE
                );
                CREATE TABLE Observation (
                    observation_id INTEGER PRIMARY KEY AUTOINCREMENT, version_id INTEGER NOT NULL,
                    factor_1 NUMERIC, factor_2 NUMERIC, factor_3 NUMERIC, factor_4 NUMERIC, factor_5 NUMERIC, factor_6 NUMERIC, factor_7 NUMERIC, factor_8 NUMERIC, factor_9 NUMERIC, factor_10 NUMERIC, factor_11 NUMERIC, factor_12 NUMERIC, factor_13 NUMERIC, factor_14 NUMERIC, factor_15 NUMERIC, factor_16 NUMERIC, factor_17 NUMERIC, factor_18 NUMERIC, factor_19 NUMERIC, factor_20 NUMERIC, factor_21 NUMERIC, factor_22 NUMERIC, factor_23 NUMERIC, factor_24 NUMERIC, factor_25 NUMERIC, factor_26 NUMERIC, factor_27 NUMERIC, factor_28 NUMERIC, factor_29 NUMERIC, factor_30 NUMERIC, factor_31 NUMERIC, factor_32 NUMERIC, factor_33 NUMERIC, factor_34 NUMERIC, factor_35 NUMERIC, factor_36 NUMERIC, factor_37 NUMERIC, factor_38 NUMERIC, factor_39 NUMERIC, factor_40 NUMERIC,
                    UNIQUE(observation_id, version_id), FOREIGN KEY(version_id) REFERENCES DataVersion(version_id) ON DELETE CASCADE
                );
                INSERT INTO Dataset(name, source_filename, source_path) VALUES ('legacy', 'legacy.csv', '/tmp/legacy.csv');
                INSERT INTO Feature(dataset_id, position, source_column, display_name, data_type, semantic_type)
                VALUES (1, 40, 'old_factor', 'old_factor', 'float64', 'Числовой');
            """)
            connection.commit()
            connection.close()
            db = Database(path)
            db.initialize()
            cols = db.fetchall("PRAGMA table_info(Observation)")
            factor_cols = [row["name"] for row in cols if row["name"].startswith("factor_")]
            self.assertEqual(len(factor_cols), 100)
            feature = db.fetchone("SELECT position FROM Feature WHERE source_column='old_factor'")
            self.assertEqual(feature["position"], 40)
            with db.connect() as migrated:
                migrated.execute(
                    "INSERT INTO Feature(dataset_id, position, source_column, display_name, data_type, semantic_type) "
                    "VALUES (1, 80, 'new_factor', 'new_factor', 'int64', 'Числовой')"
                )
            self.assertEqual(db.fetchall("PRAGMA foreign_key_check"), [])


if __name__ == "__main__":
    unittest.main()
