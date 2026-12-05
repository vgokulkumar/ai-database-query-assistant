"""Dedicated SQL validation and safety layer (separate from SQL generation)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from nlp_processor import ProcessedText
from schema_manager import DatabaseSchema
from sql_generator import GeneratedSQL

_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|ALTER|CREATE|PRAGMA|ATTACH|DETACH|VACUUM|REPLACE|TRUNCATE|EXEC|EXECUTE|UNION)\b",
    re.IGNORECASE,
)
_COMMENT_OR_MULTI_STMT = re.compile(r"(--|/\*|\*/|;\s*\S)")
_ALLOWED_OPERATIONS = {"SELECT", "INSERT", "UPDATE", "DELETE"}


@dataclass
class ValidationResult:
    valid: bool
    error: str | None = None
    is_write: bool = False
    requires_confirmation: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "valid": self.valid,
            "error": self.error,
            "is_write": self.is_write,
            "requires_confirmation": self.requires_confirmation,
        }


def validate_query(
    generated: GeneratedSQL,
    schema: DatabaseSchema,
    processed_input: ProcessedText | None = None,
    confirmed: bool = False,
) -> ValidationResult:
    """Validate generated SQL against schema, parameterization, and safety rules."""
    # 1. Block raw SQL or SQL injection markers in natural language input.
    if processed_input is not None:
        if processed_input.looks_like_raw_sql:
            return ValidationResult(
                valid=False,
                error="Direct SQL statements are not accepted. Please ask your question in plain English.",
            )
        if processed_input.has_sql_injection_markers:
            return ValidationResult(
                valid=False,
                error="Query rejected by security validation due to unsafe SQL syntax.",
            )

    sql = (generated.sql or "").strip()
    if not sql:
        return ValidationResult(valid=False, error="Generated SQL query is empty.")

    # 2. Check allowed operation
    op = generated.operation.upper()
    if op not in _ALLOWED_OPERATIONS:
        return ValidationResult(valid=False, error=f"Unsupported SQL operation: {op}")

    # 3. Reject multiple statements, comments, or DDL/dangerous keywords
    if _COMMENT_OR_MULTI_STMT.search(sql):
        return ValidationResult(
            valid=False,
            error="Multiple SQL statements and SQL comments are not permitted.",
        )

    # Strip quoted identifiers/literals before scanning for forbidden keywords
    unquoted_sql = re.sub(r'"[^"]*"', "", sql)
    if _FORBIDDEN_KEYWORDS.search(unquoted_sql):
        return ValidationResult(
            valid=False,
            error="Query contains a restricted SQL keyword and was blocked.",
        )

    # 4. Verify parameter placeholder count matches parameter list
    placeholder_count = unquoted_sql.count("?")
    if placeholder_count != len(generated.params):
        return ValidationResult(
            valid=False,
            error="Parameter count mismatch in generated SQL.",
        )

    # 5. Validate all referenced tables against discovered schema
    if not generated.referenced_tables:
        return ValidationResult(valid=False, error="No valid table referenced in query.")

    for table_name in generated.referenced_tables:
        if schema.get_table(table_name) is None:
            return ValidationResult(
                valid=False,
                error=f"Table '{table_name}' does not exist in the current database schema.",
            )

    # 6. Validate all referenced columns against discovered schema
    for table_name, col_name in generated.referenced_columns:
        tbl = schema.get_table(table_name)
        if tbl is None:
            return ValidationResult(
                valid=False,
                error=f"Table '{table_name}' does not exist in the current database schema.",
            )
        if col_name != "*" and tbl.get_column(col_name) is None:
            return ValidationResult(
                valid=False,
                error=f"Column '{col_name}' does not exist in table '{table_name}'.",
            )

    # 7. Enforce explicit confirmation for write/delete operations
    is_write = op in {"INSERT", "UPDATE", "DELETE"}
    if is_write:
        if op in {"UPDATE", "DELETE"} and " WHERE " not in unquoted_sql.upper():
            return ValidationResult(
                valid=False,
                error=f"{op} queries without a WHERE condition are blocked for safety.",
                is_write=True,
            )
        if not confirmed:
            return ValidationResult(
                valid=True,
                is_write=True,
                requires_confirmation=True,
            )

    return ValidationResult(
        valid=True,
        is_write=is_write,
        requires_confirmation=False,
    )
