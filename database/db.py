from __future__ import annotations

import sqlite3
from pathlib import Path


class Database:
    """Тонкий слой доступа к SQLite: отдельное соединение на операцию."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def initialize(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        sql = schema_path.read_text(encoding="utf-8")
        with self.connect() as connection:
            connection.executescript(sql)

    def fetchone(self, sql: str, params: tuple = ()):
        with self.connect() as connection:
            return connection.execute(sql, params).fetchone()

    def fetchall(self, sql: str, params: tuple = ()):
        with self.connect() as connection:
            return connection.execute(sql, params).fetchall()
