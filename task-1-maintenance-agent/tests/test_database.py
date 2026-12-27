import sqlite3

import pytest

from database import ComplaintRepository
from models import Category, ClassificationMethod, ComplaintRecord, Priority


@pytest.fixture
def repo(tmp_path):
    return ComplaintRepository(tmp_path / "test.db")


def make_record(text="Motor wiring is damaged", category="Electrical", priority="High"):
    return ComplaintRecord(complaint=text, category=category, priority=priority,
                           reason="r", method=ClassificationMethod.LLM)


def test_insert_and_fetch_round_trip(repo):
    stored = repo.insert(make_record())
    assert stored.id == 1

    [fetched] = repo.fetch()
    assert fetched.id == 1
    assert fetched.complaint == "Motor wiring is damaged"
    assert fetched.category == Category.ELECTRICAL
    assert fetched.priority == Priority.HIGH
    assert fetched.created_at == stored.created_at


def test_filters_and_counts(repo):
    repo.insert(make_record())
    repo.insert(make_record("Belt is noisy", "Mechanical", "Medium"))
    repo.insert(make_record("Sensor dead", "Sensor", "High"))

    assert len(repo.fetch(priority=Priority.HIGH)) == 2
    assert [r.complaint for r in repo.fetch(category=Category.MECHANICAL)] == ["Belt is noisy"]
    assert repo.count_by("priority") == {"High": 2, "Medium": 1}


def test_check_constraint_blocks_invalid_labels(repo):
    with sqlite3.connect(repo.db_path) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO maintenance_complaints (complaint, category, priority, method, created_at)"
            " VALUES ('x', 'Hydraulic', 'High', 'llm', '2026-01-01')"
        )


def test_count_by_rejects_unknown_columns(repo):
    with pytest.raises(ValueError):
        repo.count_by("complaint; DROP TABLE maintenance_complaints")
