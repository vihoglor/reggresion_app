from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class Database:
    """Тонкий слой доступа к SQLite с гарантированным закрытием соединений."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA busy_timeout = 30000")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        sql = schema_path.read_text(encoding="utf-8")
        with self.connect() as connection:
            connection.executescript(sql)
        self._migrate_factor_capacity()
        with self.connect() as connection:
            connection.executescript(sql)

    def _migrate_factor_capacity(self) -> None:
        """Upgrades databases created with the former 40-factor schema to 100 factors."""
        connection = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        try:
            connection.execute("PRAGMA foreign_keys = OFF")
            connection.execute("BEGIN IMMEDIATE")
            feature_sql_row = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='Feature'"
            ).fetchone()
            feature_sql = feature_sql_row[0] if feature_sql_row else ""
            if "BETWEEN 1 AND 40" in feature_sql:
                trigger_names = [
                    row[0] for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type='trigger'"
                    ).fetchall()
                ]
                for trigger_name in trigger_names:
                    escaped_name = str(trigger_name).replace('"', '""')
                    connection.execute(f'DROP TRIGGER IF EXISTS "{escaped_name}"')
                connection.execute("DROP TABLE IF EXISTS Feature_new")
                connection.execute("""CREATE TABLE Feature_new (
                    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    position INTEGER NOT NULL CHECK(position BETWEEN 1 AND 100),
                    source_column TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    data_type TEXT NOT NULL,
                    semantic_type TEXT NOT NULL,
                    description TEXT,
                    UNIQUE(dataset_id, position),
                    UNIQUE(feature_id, dataset_id),
                    FOREIGN KEY(dataset_id) REFERENCES Dataset(dataset_id) ON DELETE CASCADE
                )""")
                connection.execute("""INSERT INTO Feature_new(
                    feature_id, dataset_id, position, source_column, display_name,
                    data_type, semantic_type, description
                ) SELECT feature_id, dataset_id, position, source_column, display_name,
                         data_type, semantic_type, description FROM Feature""")
                connection.execute("DROP TABLE Feature")
                connection.execute("ALTER TABLE Feature_new RENAME TO Feature")

            observation_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(Observation)").fetchall()
            }
            for index in range(41, 101):
                column = f"factor_{index}"
                if column not in observation_columns:
                    connection.execute(f"ALTER TABLE Observation ADD COLUMN {column} NUMERIC")
            connection.execute("COMMIT")
            connection.execute("PRAGMA foreign_keys = ON")
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise sqlite3.IntegrityError(f"Foreign key violations after migration: {violations[:5]}")
        except Exception:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def fetchone(self, sql: str, params: tuple = ()):
        with self.connect() as connection:
            return connection.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()):
        with self.connect() as connection:
            return connection.execute(sql, params).fetchall()
