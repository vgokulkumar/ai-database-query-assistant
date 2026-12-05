"""Automatic SQLite schema discovery and metadata management."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from database import get_connection, resolve_db_path


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    not_null: bool = False
    primary_key: bool = False
    default_value: Any = None

    @property
    def is_numeric(self) -> bool:
        upper = self.data_type.upper()
        return any(tok in upper for tok in ("INT", "REAL", "NUM", "DEC", "FLOAT", "DOUBLE"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.data_type or "ANY",
            "not_null": self.not_null,
            "primary_key": self.primary_key,
            "is_numeric": self.is_numeric,
        }


@dataclass
class ForeignKeyInfo:
    from_column: str
    to_table: str
    to_column: str

    def to_dict(self) -> dict[str, str]:
        return {
            "from_column": self.from_column,
            "to_table": self.to_table,
            "to_column": self.to_column,
        }


@dataclass
class TableSchema:
    name: str
    columns: list[ColumnInfo] = field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = field(default_factory=list)
    row_count: int = 0

    @property
    def column_names(self) -> list[str]:
        return [col.name for col in self.columns]

    def get_column(self, col_name: str) -> ColumnInfo | None:
        lower = col_name.lower()
        for col in self.columns:
            if col.name.lower() == lower:
                return col
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "row_count": self.row_count,
            "columns": [c.to_dict() for c in self.columns],
            "foreign_keys": [fk.to_dict() for fk in self.foreign_keys],
        }


@dataclass
class DatabaseSchema:
    db_path: str
    tables: dict[str, TableSchema] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return len(self.tables) == 0

    @property
    def table_names(self) -> list[str]:
        return list(self.tables.keys())

    def get_table(self, table_name: str) -> TableSchema | None:
        lower = table_name.lower()
        for name, schema in self.tables.items():
            if name.lower() == lower:
                return schema
        return None

    def find_join_path(self, table_a: str, table_b: str) -> list[tuple[str, str, str, str]] | None:
        """Find a direct or 1-hop bridge-table join path between two tables.

        Returns a list of (left_table, left_col, right_table, right_col) steps.
        """
        t_a = self.get_table(table_a)
        t_b = self.get_table(table_b)
        if not t_a or not t_b or t_a.name == t_b.name:
            return None

        # Direct FK: A -> B or B -> A
        for fk in t_a.foreign_keys:
            if fk.to_table.lower() == t_b.name.lower():
                return [(t_a.name, fk.from_column, t_b.name, fk.to_column)]
        for fk in t_b.foreign_keys:
            if fk.to_table.lower() == t_a.name.lower():
                return [(t_b.name, fk.from_column, t_a.name, fk.to_column)]

        # 1-hop bridge table (e.g. students <-> enrollments <-> courses)
        for mid_table in self.tables.values():
            if mid_table.name in {t_a.name, t_b.name}:
                continue
            fk_to_a = next(
                (fk for fk in mid_table.foreign_keys if fk.to_table.lower() == t_a.name.lower()),
                None,
            )
            fk_to_b = next(
                (fk for fk in mid_table.foreign_keys if fk.to_table.lower() == t_b.name.lower()),
                None,
            )
            if fk_to_a and fk_to_b:
                return [
                    (t_a.name, fk_to_a.to_column, mid_table.name, fk_to_a.from_column),
                    (mid_table.name, fk_to_b.from_column, t_b.name, fk_to_b.to_column),
                ]

        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "is_empty": self.is_empty,
            "table_count": len(self.tables),
            "tables": [t.to_dict() for t in self.tables.values()],
        }


def load_schema(db_path: str | Path | None = None) -> DatabaseSchema:
    """Inspect a SQLite database and return its discovered schema.

    Handles empty databases gracefully by returning an empty DatabaseSchema.
    """
    resolved = resolve_db_path(db_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Database file does not exist: {resolved}")

    schema = DatabaseSchema(db_path=str(resolved))

    with get_connection(resolved, read_only=True) as conn:
        cursor = conn.cursor()
        table_rows = cursor.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
            """
        ).fetchall()

        for row in table_rows:
            table_name = row["name"]
            quoted = f'"{table_name.replace(chr(34), chr(34) * 2)}"'

            col_rows = cursor.execute(f"PRAGMA table_info({quoted});").fetchall()
            columns = [
                ColumnInfo(
                    name=col["name"],
                    data_type=col["type"] or "TEXT",
                    not_null=bool(col["notnull"]),
                    primary_key=bool(col["pk"]),
                    default_value=col["dflt_value"],
                )
                for col in col_rows
            ]

            fk_rows = cursor.execute(f"PRAGMA foreign_key_list({quoted});").fetchall()
            foreign_keys = [
                ForeignKeyInfo(
                    from_column=fk["from"],
                    to_table=fk["table"],
                    to_column=fk["to"],
                )
                for fk in fk_rows
            ]

            try:
                count_row = cursor.execute(f"SELECT COUNT(*) AS cnt FROM {quoted};").fetchone()
                row_count = int(count_row["cnt"]) if count_row else 0
            except sqlite3.Error:
                row_count = 0

            schema.tables[table_name] = TableSchema(
                name=table_name,
                columns=columns,
                foreign_keys=foreign_keys,
                row_count=row_count,
            )

    return schema


_BUNDLED_SAMPLE_QUESTIONS: dict[str, list[dict[str, str]]] = {
    "sample.db": [
        {"label": "Show all students", "query": "Show all students"},
        {"label": "Student names & grades", "query": "Show student names and grades"},
        {"label": "Students from Chennai", "query": "Find students from Chennai"},
        {"label": "Older than 20", "query": "Find students older than 20"},
        {"label": "Count all students", "query": "Count all students"},
        {"label": "Top 3 students", "query": "Show the top 3 students"},
        {"label": "Sort by age", "query": "Sort students by age"},
        {"label": "Average student age", "query": "Find the average student age"},
        {"label": "Students per city", "query": "Count students in each city"},
        {"label": "Grade is A", "query": "Show students whose grade is A"},
        {"label": "Students per course (JOIN)", "query": "Show students enrolled in each course"},
        {"label": "Students & instructors", "query": "Show names of students and their instructor"},
    ],
    "ecommerce.db": [
        {"label": "Show all products", "query": "Show all products"},
        {"label": "Show all customers", "query": "Show all customers"},
        {"label": "Customers from Mumbai", "query": "Find customers from Mumbai"},
        {"label": "Products price > 50", "query": "Find products with price greater than 50"},
        {"label": "Count all orders", "query": "Count all orders"},
        {"label": "Sort products by price", "query": "Sort products by price"},
        {"label": "Average product price", "query": "Find the average product price"},
        {"label": "Customers per city", "query": "Count customers in each city"},
        {"label": "Orders & customers (JOIN)", "query": "Show orders and customers"},
    ],
    "library.db": [
        {"label": "Show all books", "query": "Show all books"},
        {"label": "Show all authors", "query": "Show all authors"},
        {"label": "Count all books", "query": "Count all books"},
        {"label": "Sort books by year", "query": "Sort books by published_year"},
        {"label": "Average book copies", "query": "Find the average book copies"},
        {"label": "Books per genre", "query": "Count books in each genre"},
        {"label": "Books & authors (JOIN)", "query": "Show books and authors"},
        {"label": "Loans & books (JOIN)", "query": "Show loans and books"},
    ],
    "hospital.db": [
        {"label": "Show all doctors", "query": "Show all doctors"},
        {"label": "Show all patients", "query": "Show all patients"},
        {"label": "Patients from Chennai", "query": "Find patients from Chennai"},
        {"label": "Patients older than 40", "query": "Find patients older than 40"},
        {"label": "Count appointments", "query": "Count all appointments"},
        {"label": "Average appointment fee", "query": "Find the average appointment fee"},
        {"label": "Patients per city", "query": "Count patients in each city"},
        {"label": "Appointments & doctors (JOIN)", "query": "Show appointments and doctors"},
    ],
    "company.db": [
        {"label": "Show all employees", "query": "Show all employees"},
        {"label": "Show all departments", "query": "Show all departments"},
        {"label": "Employees from Bengaluru", "query": "Find employees from Bengaluru"},
        {"label": "Salary > 100000", "query": "Find employees with salary greater than 100000"},
        {"label": "Count all employees", "query": "Count all employees"},
        {"label": "Sort by salary", "query": "Sort employees by salary"},
        {"label": "Average salary", "query": "Find the average employee salary"},
        {"label": "Employees per city", "query": "Count employees in each city"},
        {"label": "Employees & departments (JOIN)", "query": "Show employees and departments"},
    ],
}


def generate_sample_questions(schema: DatabaseSchema) -> list[dict[str, str]]:
    """Return curated sample questions for bundled DBs or generate them from schema entities."""
    if schema.is_empty:
        return []

    db_name = Path(schema.db_path).name.lower()
    if db_name in _BUNDLED_SAMPLE_QUESTIONS:
        return list(_BUNDLED_SAMPLE_QUESTIONS[db_name])

    questions: list[dict[str, str]] = []
    tables = list(schema.tables.values())
    primary = tables[0]

    questions.append({"label": f"Show all {primary.name}", "query": f"Show all {primary.name}"})
    questions.append({"label": f"Count {primary.name}", "query": f"Count all {primary.name}"})
    questions.append({"label": f"Top 3 {primary.name}", "query": f"Show the top 3 {primary.name}"})

    # Numeric column queries (sort & average)
    num_col = next((c for c in primary.columns if c.is_numeric and not c.primary_key), None)
    if num_col:
        questions.append(
            {"label": f"Sort by {num_col.name}", "query": f"Sort {primary.name} by {num_col.name}"}
        )
        questions.append(
            {"label": f"Average {num_col.name}", "query": f"Find the average {primary.name} {num_col.name}"}
        )

    # Text column grouping
    text_col = next((c for c in primary.columns if not c.is_numeric and not c.primary_key), None)
    if text_col:
        questions.append(
            {"label": f"{primary.name} per {text_col.name}", "query": f"Count {primary.name} in each {text_col.name}"}
        )

    # Additional tables and foreign-key joins
    for tbl in tables[1:3]:
        questions.append({"label": f"Show all {tbl.name}", "query": f"Show all {tbl.name}"})
        if schema.find_join_path(primary.name, tbl.name):
            questions.append(
                {
                    "label": f"{primary.name} & {tbl.name} (JOIN)",
                    "query": f"Show {primary.name} and {tbl.name}",
                }
            )

    return questions
