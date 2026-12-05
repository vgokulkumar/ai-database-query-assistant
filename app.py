"""Flask application for the AI Database Query Assistant."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from database import (
    BASE_DIR,
    DEFAULT_DB_PATH,
    initialize_all_sample_databases,
    initialize_sample_database,
    list_available_databases,
    resolve_db_path,
)
from entity_extractor import extract_entities
from intent_classifier import IntentClassifier
from nlp_processor import process_query
from query_executor import execute_query
from query_history import QueryHistory
from schema_manager import generate_sample_questions, load_schema
from sql_generator import generate_sql
from sql_validator import validate_query


def create_app(db_path: str | Path | None = None, history_path: Path | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)

    if db_path:
        resolved_db = resolve_db_path(db_path)
    else:
        initialize_all_sample_databases()
        resolved_db = DEFAULT_DB_PATH
    app.config["ACTIVE_DB_PATH"] = resolved_db

    classifier = IntentClassifier()
    history = QueryHistory(persist_path=history_path)

    def current_db() -> Path:
        return Path(app.config["ACTIVE_DB_PATH"])

    def _schema_payload(schema_obj: Any) -> dict[str, Any]:
        payload = schema_obj.to_dict()
        payload["available_databases"] = list_available_databases()
        payload["sample_questions"] = generate_sample_questions(schema_obj)
        return payload

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/schema")
    def api_schema() -> Any:
        try:
            schema = load_schema(current_db())
            return jsonify(_schema_payload(schema))
        except FileNotFoundError:
            return jsonify({"error": "Active database file could not be found."}), 404
        except sqlite3.DatabaseError:
            return jsonify({"error": "Selected file is not a valid SQLite database."}), 400

    @app.post("/api/database")
    def api_switch_database() -> Any:
        data = request.get_json(silent=True) or {}
        if data.get("reset"):
            target = initialize_sample_database(DEFAULT_DB_PATH)
            app.config["ACTIVE_DB_PATH"] = target
            schema = load_schema(target)
            return jsonify(_schema_payload(schema))

        raw_path = (data.get("db_path") or "").strip()
        if not raw_path:
            return jsonify({"error": "Please provide a SQLite database path."}), 400

        candidate = resolve_db_path(raw_path)
        if not candidate.exists() or not candidate.is_file():
            return jsonify({"error": "The specified SQLite database file does not exist."}), 404

        try:
            schema = load_schema(candidate)
        except sqlite3.DatabaseError:
            return jsonify({"error": "The specified file is not a valid SQLite database."}), 400

        app.config["ACTIVE_DB_PATH"] = candidate
        return jsonify(_schema_payload(schema))

    @app.post("/api/database/upload")
    def api_upload_database() -> Any:
        uploaded = request.files.get("file")
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "Please select a .db file to upload."}), 400

        safe_name = secure_filename(uploaded.filename)
        if not safe_name.lower().endswith(".db"):
            return jsonify({"error": "invalid file type give .db file"}), 400

        upload_dir = BASE_DIR / "database" / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = (upload_dir / safe_name).resolve()
        uploaded.save(str(dest_path))

        try:
            schema = load_schema(dest_path)
        except sqlite3.DatabaseError:
            dest_path.unlink(missing_ok=True)
            return jsonify({"error": "The uploaded file is not a valid SQLite database."}), 400

        app.config["ACTIVE_DB_PATH"] = dest_path
        return jsonify(_schema_payload(schema))

    @app.post("/api/query")
    def api_query() -> Any:
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        confirmed = bool(data.get("confirmed", False))

        if not question:
            return jsonify({"status": "error", "error": "Please enter a natural language question."}), 400

        try:
            schema = load_schema(current_db())
        except (FileNotFoundError, sqlite3.DatabaseError):
            return jsonify({"status": "error", "error": "Unable to read the active SQLite database."}), 500

        processed = process_query(question)

        # Reject direct raw SQL or SQL injection attempts before generation
        if processed.looks_like_raw_sql or processed.has_sql_injection_markers:
            msg = (
                "Direct SQL statements and unsafe SQL syntax are not accepted. "
                "Please ask your question in plain English."
            )
            history.add(
                question=question,
                sql="",
                intent="BLOCKED",
                intent_source="security-validator",
                status="error",
                nl_response=msg,
            )
            return jsonify(
                {
                    "status": "error",
                    "error": msg,
                    "nl_response": msg,
                    "history": history.list_entries(),
                    "stats": history.stats(),
                }
            ), 400

        intent_result = classifier.classify(processed)
        entities = extract_entities(processed, intent_result.intent, schema)

        if entities.clarification_needed:
            history.add(
                question=question,
                sql="",
                intent=intent_result.intent,
                intent_source=intent_result.source,
                status="clarification",
                nl_response=entities.clarification_needed,
            )
            return jsonify(
                {
                    "status": "clarification",
                    "nl_response": entities.clarification_needed,
                    "intent": intent_result.to_dict(),
                    "entities": entities.to_dict(),
                    "history": history.list_entries(),
                    "stats": history.stats(),
                }
            )

        try:
            generated = generate_sql(intent_result.intent, entities, schema)
        except ValueError as exc:
            msg = str(exc)
            history.add(
                question=question,
                sql="",
                intent=intent_result.intent,
                intent_source=intent_result.source,
                status="error",
                nl_response=msg,
            )
            return jsonify(
                {
                    "status": "error",
                    "error": msg,
                    "nl_response": msg,
                    "history": history.list_entries(),
                    "stats": history.stats(),
                }
            ), 400

        validation = validate_query(generated, schema, processed_input=processed, confirmed=confirmed)
        if not validation.valid:
            msg = validation.error or "Query validation failed."
            history.add(
                question=question,
                sql=generated.sql,
                intent=intent_result.intent,
                intent_source=intent_result.source,
                status="error",
                nl_response=msg,
            )
            return jsonify(
                {
                    "status": "error",
                    "error": msg,
                    "nl_response": msg,
                    "generated_sql": generated.to_dict(),
                    "intent": intent_result.to_dict(),
                    "history": history.list_entries(),
                    "stats": history.stats(),
                }
            ), 400

        if validation.requires_confirmation:
            return jsonify(
                {
                    "status": "confirmation_required",
                    "nl_response": (
                        f"This {generated.operation} operation will modify the database. "
                        "Review the generated SQL and confirm to proceed."
                    ),
                    "generated_sql": generated.to_dict(),
                    "intent": intent_result.to_dict(),
                    "entities": entities.to_dict(),
                }
            )

        exec_result = execute_query(generated, validation, intent_result.intent, db_path=current_db())
        if not exec_result.success:
            status_label = "error"
        elif exec_result.row_count == 0 and generated.operation == "SELECT":
            status_label = "empty"
        else:
            status_label = "success"

        history.add(
            question=question,
            sql=generated.sql,
            intent=intent_result.intent,
            intent_source=intent_result.source,
            status=status_label,
            row_count=exec_result.row_count if generated.operation == "SELECT" else exec_result.affected_rows,
            execution_time_ms=exec_result.execution_time_ms,
            nl_response=exec_result.nl_response,
        )

        # Refresh schema after successful write operations so row counts stay accurate
        updated_schema = load_schema(current_db()).to_dict() if (exec_result.success and validation.is_write) else None

        return jsonify(
            {
                "status": status_label,
                "nl_response": exec_result.nl_response,
                "intent": intent_result.to_dict(),
                "entities": entities.to_dict(),
                "generated_sql": generated.to_dict(),
                "result": exec_result.to_dict(),
                "schema": updated_schema,
                "history": history.list_entries(),
                "stats": history.stats(),
            }
        )

    @app.get("/api/history")
    def api_get_history() -> Any:
        return jsonify(
            {
                "history": history.list_entries(),
                "stats": history.stats(),
            }
        )

    @app.delete("/api/history")
    def api_clear_history() -> Any:
        history.clear()
        return jsonify({"history": [], "stats": history.stats()})

    return app


app = create_app(history_path=BASE_DIR / "database" / "query_history.json")

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
