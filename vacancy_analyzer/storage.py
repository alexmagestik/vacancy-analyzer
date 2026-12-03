"""Сохранение анализов в локальную SQLite-базу."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .config import Settings
from .models import AnalysisRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    title TEXT NOT NULL,
    company TEXT NOT NULL DEFAULT '',
    recommendation TEXT NOT NULL DEFAULT '',
    attractiveness_score INTEGER NOT NULL DEFAULT 0,
    match_score INTEGER NOT NULL DEFAULT 0,
    model TEXT NOT NULL DEFAULT '',
    source_type TEXT NOT NULL DEFAULT '',
    source_name TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at
    ON analyses (created_at DESC);
"""


class StorageError(RuntimeError):
    """Ошибка сохранения или чтения истории."""


@contextmanager
def _connect(db_path: Path):
    try:
        connection = sqlite3.connect(db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise StorageError(f"Ошибка базы данных: {exc}") from exc


def ensure_db(settings: Settings) -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with _connect(settings.db_path) as connection:
        connection.executescript(SCHEMA)
        connection.execute("PRAGMA journal_mode=WAL;")


def save_record(record: AnalysisRecord, settings: Settings) -> None:
    ensure_db(settings)
    payload = record.model_dump_json()
    with _connect(settings.db_path) as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO analyses (
                id, created_at, title, company, recommendation,
                attractiveness_score, match_score, model,
                source_type, source_name, payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.created_at,
                record.analysis.title,
                record.analysis.company,
                record.analysis.recommendation,
                record.analysis.attractiveness_score,
                record.analysis.match_score,
                record.model,
                record.source_type,
                record.source_name,
                payload,
            ),
        )


def list_records(settings: Settings, limit: int = 100) -> list[AnalysisRecord]:
    ensure_db(settings)
    with _connect(settings.db_path) as connection:
        rows = connection.execute(
            """
            SELECT payload FROM analyses
            ORDER BY datetime(created_at) DESC, rowid DESC
            LIMIT ?
            """,
            (max(1, limit),),
        ).fetchall()

    records: list[AnalysisRecord] = []
    for row in rows:
        try:
            records.append(AnalysisRecord.model_validate_json(row["payload"]))
        except ValueError:
            # Повреждённая запись не должна ломать всю историю.
            continue
    return records


def get_record(record_id: str, settings: Settings) -> AnalysisRecord | None:
    ensure_db(settings)
    with _connect(settings.db_path) as connection:
        row = connection.execute(
            "SELECT payload FROM analyses WHERE id = ?", (record_id,)
        ).fetchone()
    if row is None:
        return None
    try:
        return AnalysisRecord.model_validate_json(row["payload"])
    except ValueError:
        return None


def delete_record(record_id: str, settings: Settings) -> bool:
    ensure_db(settings)
    with _connect(settings.db_path) as connection:
        cursor = connection.execute("DELETE FROM analyses WHERE id = ?", (record_id,))
        return cursor.rowcount > 0


def count_records(settings: Settings) -> int:
    ensure_db(settings)
    with _connect(settings.db_path) as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM analyses").fetchone()
    return int(row["total"]) if row else 0
