"""Safe SQLite query execution and natural language response generation."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from database import get_connection
from sql_generator import GeneratedSQL
from sql_validator import ValidationResult


@dataclass
class ExecutionResult:
    success: bool
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    affected_rows: int = 0
    nl_response: str = ""
    error: str | None = None
    execution_time_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "columns": self.columns,
            "rows": self.rows,
            "row_count": self.row_count,
            "affected_rows": self.affected_rows,
            "nl_response": self.nl_response,
            "error": self.error,
            "execution_time_ms": round(self.execution_time_ms, 2),
        }


def _format_nl_response(
    generated: GeneratedSQL,
    intent: str,
    columns: list[str],
    rows: list[dict[str, Any]],
    affected_rows: int,
) -> str:
    """Build a truthful, human-readable summary directly from actual query results."""
    op = generated.operation.upper()
    primary_table = generated.referenced_tables[0] if generated.referenced_tables else "records"

    if op == "INSERT":
        return f"Successfully inserted {affected_rows} record into {primary_table}."
    if op == "UPDATE":
        if affected_rows == 0:
            return f"No records matched your condition in {primary_table}; nothing was updated."
        noun = "record" if affected_rows == 1 else "records"
        return f"Successfully updated {affected_rows} {noun} in {primary_table}."
    if op == "DELETE":
        if affected_rows == 0:
            return f"No records matched your condition in {primary_table}; nothing was deleted."
        noun = "record" if affected_rows == 1 else "records"
        return f"Successfully deleted {affected_rows} {noun} from {primary_table}."

    # SELECT / COUNT / AGGREGATE
    if not rows:
        return "No records matched your request."

    if intent == "COUNT" and len(rows) == 1 and "total_count" in rows[0]:
        count_val = rows[0]["total_count"]
        return f"There are {count_val} {primary_table} matching your request."

    if intent == "AGGREGATE" and len(rows) == 1 and len(columns) == 1:
        col_key = columns[0]
        val = rows[0][col_key]
        if val is None:
            return "No matching numeric values were found to aggregate."
        formatted_val = round(val, 2) if isinstance(val, float) else val
        label = col_key.replace("_", " ")
        return f"The {label} is {formatted_val}."

    count = len(rows)
    if count == 1:
        return f"Found 1 matching record."
    return f"Found {count} {primary_table if len(generated.referenced_tables) == 1 else 'records'}."


def execute_query(
    generated: GeneratedSQL,
    validation: ValidationResult,
    intent: str,
    db_path: str | Path | None = None,
) -> ExecutionResult:
    """Execute a validated SQL query against SQLite with transaction safety."""
    if not validation.valid:
        return ExecutionResult(
            success=False,
            error=validation.error or "Query failed validation.",
            nl_response=validation.error or "Query failed validation.",
        )

    if validation.requires_confirmation:
        return ExecutionResult(
            success=False,
            error="Explicit user confirmation is required before modifying data.",
            nl_response="Please confirm this data modification before it is executed.",
        )

    is_write = validation.is_write
    start = time.perf_counter()

    try:
        with get_connection(db_path=db_path, read_only=not is_write) as conn:
            cursor = conn.cursor()
            if is_write:
                try:
                    cursor.execute("BEGIN;")
                    cursor.execute(generated.sql, generated.params)
                    affected = cursor.rowcount if cursor.rowcount is not None else 0
                    conn.commit()
                except sqlite3.Error:
                    conn.rollback()
                    raise

                elapsed_ms = (time.perf_counter() - start) * 1000.0
                nl_msg = _format_nl_response(generated, intent, [], [], affected)
                return ExecutionResult(
                    success=True,
                    columns=[],
                    rows=[],
                    row_count=0,
                    affected_rows=affected,
                    nl_response=nl_msg,
                    execution_time_ms=elapsed_ms,
                )

            # Read-only SELECT execution
            cursor.execute(generated.sql, generated.params)
            fetched = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = [{col: row[col] for col in columns} for row in fetched]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            nl_msg = _format_nl_response(generated, intent, columns, rows, 0)
            return ExecutionResult(
                success=True,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                affected_rows=0,
                nl_response=nl_msg,
                execution_time_ms=elapsed_ms,
            )

    except sqlite3.IntegrityError:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        msg = "Database constraint error: the operation violates a table constraint or foreign key."
        return ExecutionResult(
            success=False,
            error=msg,
            nl_response=msg,
            execution_time_ms=elapsed_ms,
        )
    except sqlite3.Error:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        msg = "A database error occurred while executing the query."
        return ExecutionResult(
            success=False,
            error=msg,
            nl_response=msg,
            execution_time_ms=elapsed_ms,
        )
