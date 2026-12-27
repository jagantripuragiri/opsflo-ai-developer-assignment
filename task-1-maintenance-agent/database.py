"""SQLite storage for classified maintenance complaints.

The table enforces the allowed categories / priorities with CHECK constraints, so even
a bug elsewhere in the app cannot store an invalid label (defence in depth on top of
the Pydantic validation). All queries use parameter binding - never string formatting.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from models import Category, ClassificationMethod, ComplaintRecord, Priority


def _in_list(enum_cls) -> str:
    return ", ".join(f"'{member.value}'" for member in enum_cls)


CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS maintenance_complaints (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint   TEXT    NOT NULL,
    category    TEXT    NOT NULL CHECK (category IN ({_in_list(Category)})),
    priority    TEXT    NOT NULL CHECK (priority IN ({_in_list(Priority)})),
    reason      TEXT    NOT NULL DEFAULT '',
    method      TEXT    NOT NULL CHECK (method IN ({_in_list(ClassificationMethod)})),
    created_at  DATETIME NOT NULL
);
"""
CREATE_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_complaints_priority ON maintenance_complaints (priority);"
)


class ComplaintRepository:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, always close."""
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(CREATE_TABLE_SQL)
            conn.execute(CREATE_INDEX_SQL)

    def insert(self, record: ComplaintRecord) -> ComplaintRecord:
        """Store a record and return a copy that includes the new row id."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO maintenance_complaints
                    (complaint, category, priority, reason, method, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.complaint,
                    record.category.value,
                    record.priority.value,
                    record.reason,
                    record.method.value,
                    record.created_at.isoformat(),
                ),
            )
            return record.model_copy(update={"id": cursor.lastrowid})

    def fetch(
        self,
        limit: int = 20,
        priority: Priority | None = None,
        category: Category | None = None,
    ) -> list[ComplaintRecord]:
        """Return the most recent complaints, optionally filtered."""
        clauses, params = [], []
        if priority:
            clauses.append("priority = ?")
            params.append(priority.value)
        if category:
            clauses.append("category = ?")
            params.append(category.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM maintenance_complaints {where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count_by(self, column: str) -> dict[str, int]:
        """Simple summary, e.g. count_by('priority') -> {'High': 3, ...}."""
        if column not in {"category", "priority", "method"}:  # whitelist: never interpolate input
            raise ValueError(f"cannot group by {column!r}")
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {column} AS key, COUNT(*) AS n FROM maintenance_complaints GROUP BY {column}"
            ).fetchall()
        return {row["key"]: row["n"] for row in rows}

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ComplaintRecord:
        return ComplaintRecord(
            id=row["id"],
            complaint=row["complaint"],
            category=row["category"],
            priority=row["priority"],
            reason=row["reason"],
            method=row["method"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )
