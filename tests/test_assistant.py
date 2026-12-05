"""Comprehensive automated test suite for the AI Database Query Assistant."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app import create_app
from database import initialize_all_sample_databases, initialize_sample_database
from entity_extractor import extract_entities
from intent_classifier import IntentClassifier
from nlp_processor import process_query
from query_executor import execute_query
from schema_manager import load_schema
from sql_generator import GeneratedSQL, generate_sql
from sql_validator import validate_query


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_sample.db"
    initialize_sample_database(db_file)
    return db_file


@pytest.fixture()
def client(temp_db: Path, tmp_path: Path):
    app = create_app(db_path=temp_db, history_path=tmp_path / "history.json")
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_database_idempotent_initialization(tmp_path: Path) -> None:
    db_file = tmp_path / "idempotent.db"
    initialize_sample_database(db_file)
    initialize_sample_database(db_file)
    schema = load_schema(db_file)
    assert schema.tables["students"].row_count == 10
    assert schema.tables["courses"].row_count == 5
    assert schema.tables["enrollments"].row_count == 15


def test_empty_database_handling(tmp_path: Path) -> None:
    empty_db = tmp_path / "empty.db"
    sqlite3.connect(str(empty_db)).close()
    schema = load_schema(empty_db)
    assert schema.is_empty is True
    assert schema.table_names == []

    processed = process_query("Show all students")
    entities = extract_entities(processed, "SELECT", schema)
    assert entities.clarification_needed is not None


def test_intent_classification_hybrid() -> None:
    clf = IntentClassifier()
    cases = [
        ("Show all students", "SELECT"),
        ("Count all students", "COUNT"),
        ("Find the average student age", "AGGREGATE"),
        ("Add a new student named Kiran age 20 grade A city Chennai", "INSERT"),
        ("Update student grade to A where id is 1", "UPDATE"),
        ("Delete student where id is 5", "DELETE"),
    ]
    for text, expected in cases:
        res = clf.classify(process_query(text))
        assert res.intent == expected


@pytest.mark.parametrize(
    "question,expected_min_rows,check_fn",
    [
        ("Show all students", 10, lambda rows: len(rows) == 10),
        ("Show student names and grades", 10, lambda rows: set(rows[0].keys()) == {"name", "grade"}),
        ("Find students from Chennai", 3, lambda rows: all(r["city"] == "Chennai" for r in rows)),
        ("Find students older than 20", 5, lambda rows: all(r["age"] > 20 for r in rows)),
        ("Count all students", 1, lambda rows: rows[0]["total_count"] == 10),
        ("Show the top 3 students", 3, lambda rows: len(rows) == 3),
        ("Sort students by age", 10, lambda rows: [r["age"] for r in rows] == sorted(r["age"] for r in rows)),
        ("Find the average student age", 1, lambda rows: 18 < rows[0]["avg_age"] < 25),
        ("Count students in each city", 4, lambda rows: sum(r["total_count"] for r in rows) == 10),
        ("Show students whose grade is A", 5, lambda rows: all(r["grade"] == "A" for r in rows)),
        ("Show students enrolled in each course", 15, lambda rows: "courses_name" in rows[0] and "students_name" in rows[0]),
    ],
)
def test_example_queries_end_to_end(client, question: str, expected_min_rows: int, check_fn) -> None:
    resp = client.post("/api/query", json={"question": question})
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert data["status"] == "success"
    rows = data["result"]["rows"]
    assert len(rows) >= expected_min_rows
    assert check_fn(rows)


def test_invalid_table_returns_clarification(client) -> None:
    resp = client.post("/api/query", json={"question": "Show all teachers"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "clarification"
    assert "teachers" in data["nl_response"].lower()


def test_empty_result_handling(client) -> None:
    resp = client.post("/api/query", json={"question": "Find students from Antarctica"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "empty"
    assert data["result"]["row_count"] == 0
    assert "no records" in data["nl_response"].lower()


def test_sql_injection_and_raw_sql_blocked(client) -> None:
    for unsafe in [
        "SELECT * FROM students;",
        "Show students; DROP TABLE students;--",
        "Find students from Chennai OR 1=1",
    ]:
        resp = client.post("/api/query", json={"question": unsafe})
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["status"] == "error"


def test_validator_rejects_invalid_column(temp_db: Path) -> None:
    schema = load_schema(temp_db)
    bad_sql = GeneratedSQL(
        sql='SELECT "nonexistent" FROM "students";',
        params=[],
        operation="SELECT",
        referenced_tables=["students"],
        referenced_columns=[("students", "nonexistent")],
    )
    res = validate_query(bad_sql, schema)
    assert res.valid is False
    assert "does not exist" in (res.error or "")


def test_write_requires_confirmation_then_executes(client) -> None:
    question = "Add a new student named Kiran, age 20, grade A, city Chennai"
    # Step 1: Without confirmation -> blocked pending confirmation
    resp1 = client.post("/api/query", json={"question": question, "confirmed": False})
    assert resp1.status_code == 200
    data1 = resp1.get_json()
    assert data1["status"] == "confirmation_required"

    # Step 2: With confirmation -> executes
    resp2 = client.post("/api/query", json={"question": question, "confirmed": True})
    assert resp2.status_code == 200
    data2 = resp2.get_json()
    assert data2["status"] == "success"
    assert data2["result"]["affected_rows"] == 1

    # Verify count increased to 11
    resp3 = client.post("/api/query", json={"question": "Count all students"})
    assert resp3.get_json()["result"]["rows"][0]["total_count"] == 11


def test_update_and_delete_confirmation_flow(client) -> None:
    # Update without WHERE -> clarification
    bad_upd = client.post("/api/query", json={"question": "Update student grade to A", "confirmed": True})
    assert bad_upd.get_json()["status"] == "clarification"

    # Valid update with confirmation
    upd = client.post(
        "/api/query",
        json={"question": "Update student grade to A where id is 2", "confirmed": True},
    )
    assert upd.status_code == 200
    assert upd.get_json()["result"]["affected_rows"] == 1

    # Valid delete with confirmation
    dele = client.post(
        "/api/query",
        json={"question": "Delete student where id is 9", "confirmed": True},
    )
    assert dele.status_code == 200
    assert dele.get_json()["result"]["affected_rows"] == 1


def test_history_and_stats_tracking(client) -> None:
    client.post("/api/query", json={"question": "Show all students"})
    client.post("/api/query", json={"question": "Show all teachers"})
    hist_resp = client.get("/api/history")
    assert hist_resp.status_code == 200
    data = hist_resp.get_json()
    assert data["stats"]["total_queries"] == 2
    assert data["stats"]["successful_queries"] == 1
    assert data["stats"]["clarifications"] == 1


def test_switch_compatible_existing_database(client, tmp_path: Path) -> None:
    other_db = tmp_path / "inventory.db"
    conn = sqlite3.connect(str(other_db))
    conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, price REAL);")
    conn.execute("INSERT INTO products (name, price) VALUES ('Keyboard', 49.99), ('Mouse', 25.00);")
    conn.commit()
    conn.close()

    switch_resp = client.post("/api/database", json={"db_path": str(other_db)})
    assert switch_resp.status_code == 200
    assert switch_resp.get_json()["tables"][0]["name"] == "products"

    q_resp = client.post("/api/query", json={"question": "Find the average product price"})
    assert q_resp.status_code == 200
    assert q_resp.get_json()["status"] == "success"
    assert abs(q_resp.get_json()["result"]["rows"][0]["avg_price"] - 37.495) < 0.01


def test_all_sample_databases_initialized_and_queryable(client) -> None:
    paths = initialize_all_sample_databases()
    assert len(paths) == 5
    for p in paths:
        assert p.exists()

    checks = [
        ("database/ecommerce.db", "Show all products", 5),
        ("database/library.db", "Show all books", 5),
        ("database/hospital.db", "Show all doctors", 4),
        ("database/company.db", "Show all employees", 6),
    ]
    for db_rel, question, min_rows in checks:
        sw = client.post("/api/database", json={"db_path": db_rel})
        assert sw.status_code == 200
        qr = client.post("/api/query", json={"question": question})
        assert qr.status_code == 200
        assert qr.get_json()["status"] == "success"
        assert qr.get_json()["result"]["row_count"] >= min_rows


def test_student_and_instructor_names_join(client) -> None:
    resp = client.post("/api/query", json={"question": "show names of students and their instructor"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    rows = data["result"]["rows"]
    assert len(rows) == 15
    assert "name" in rows[0] and "instructor" in rows[0]


def test_upload_database_validation(client, tmp_path: Path) -> None:
    import io

    # Invalid file extension
    bad_resp = client.post(
        "/api/database/upload",
        data={"file": (io.BytesIO(b"not a db"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400
    assert bad_resp.get_json()["error"] == "invalid file type give .db file"

    # Valid .db upload
    valid_db = tmp_path / "uploaded_test.db"
    conn = sqlite3.connect(str(valid_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT);")
    conn.execute("INSERT INTO items (label) VALUES ('Alpha');")
    conn.commit()
    conn.close()

    with valid_db.open("rb") as f:
        ok_resp = client.post(
            "/api/database/upload",
            data={"file": (f, "uploaded_test.db")},
            content_type="multipart/form-data",
        )
    assert ok_resp.status_code == 200
    upload_data = ok_resp.get_json()
    assert upload_data["tables"][0]["name"] == "items"
    assert any("items" in q["query"].lower() for q in upload_data["sample_questions"])


def test_per_database_sample_questions(client) -> None:
    for db_rel, expected_keyword in [
        ("database/sample.db", "students"),
        ("database/ecommerce.db", "products"),
        ("database/library.db", "books"),
        ("database/hospital.db", "patients"),
        ("database/company.db", "employees"),
    ]:
        res = client.post("/api/database", json={"db_path": db_rel})
        assert res.status_code == 200
        questions = res.get_json()["sample_questions"]
        assert len(questions) >= 5
        assert any(expected_keyword in q["query"].lower() for q in questions)
