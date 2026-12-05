"""Database connection and sample database initialization for SQLite."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "sample.db"

SAMPLE_STUDENTS = [
    (1, "Aarav Sharma", 21, "A", "Chennai"),
    (2, "Diya Nair", 19, "B", "Bengaluru"),
    (3, "Rohan Verma", 22, "A", "Hyderabad"),
    (4, "Meera Krishnan", 20, "A", "Chennai"),
    (5, "Karthik Reddy", 23, "C", "Hyderabad"),
    (6, "Ananya Iyer", 18, "B", "Mumbai"),
    (7, "Vikram Patel", 21, "B", "Pune"),
    (8, "Sneha Menon", 24, "A", "Chennai"),
    (9, "Siddharth Rao", 20, "C", "Bengaluru"),
    (10, "Priya Subramanian", 22, "A", "Coimbatore"),
]

SAMPLE_COURSES = [
    (1, "Database Systems", 4, "Dr. R. Narayanan"),
    (2, "Natural Language Processing", 3, "Dr. S. Kulkarni"),
    (3, "Machine Learning", 4, "Dr. P. Deshmukh"),
    (4, "Data Structures", 3, "Prof. K. Srinivasan"),
    (5, "Web Development", 3, "Prof. M. Chatterjee"),
]

SAMPLE_ENROLLMENTS = [
    (1, 1, 1, "Fall 2025"),
    (2, 1, 2, "Fall 2025"),
    (3, 2, 1, "Fall 2025"),
    (4, 2, 4, "Fall 2025"),
    (5, 3, 3, "Fall 2025"),
    (6, 4, 1, "Fall 2025"),
    (7, 4, 2, "Fall 2025"),
    (8, 5, 4, "Fall 2025"),
    (9, 6, 5, "Fall 2025"),
    (10, 7, 3, "Fall 2025"),
    (11, 8, 2, "Fall 2025"),
    (12, 8, 3, "Fall 2025"),
    (13, 9, 5, "Fall 2025"),
    (14, 10, 1, "Fall 2025"),
    (15, 10, 3, "Fall 2025"),
]


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve and validate a SQLite database path."""
    if db_path is None:
        return DEFAULT_DB_PATH
    path = Path(db_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path.resolve()


@contextmanager
def get_connection(
    db_path: str | Path | None = None,
    read_only: bool = True,
) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection configured with row_factory and foreign keys.

    Uses SQLite URI mode `mode=ro` when `read_only=True` and the file exists,
    preventing accidental writes at the database driver level as well.
    """
    resolved = resolve_db_path(db_path)
    if read_only:
        if not resolved.exists():
            raise FileNotFoundError(f"Database file not found: {resolved}")
        uri = f"{resolved.as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    else:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(resolved), timeout=10.0)

    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
    finally:
        conn.close()


def initialize_sample_database(db_path: str | Path | None = None) -> Path:
    """Create and seed the sample database idempotently without duplicating rows."""
    resolved = resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    with get_connection(resolved, read_only=False) as conn:
        cursor = conn.cursor()
        cursor.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                age INTEGER NOT NULL,
                grade TEXT NOT NULL,
                city TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS courses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                credits INTEGER NOT NULL,
                instructor TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS enrollments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                course_id INTEGER NOT NULL,
                semester TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE
            );
            """
        )

        # Seed only if tables are empty to avoid duplicate records across restarts.
        if cursor.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO students (id, name, age, grade, city) VALUES (?, ?, ?, ?, ?)",
                SAMPLE_STUDENTS,
            )

        if cursor.execute("SELECT COUNT(*) FROM courses").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO courses (id, name, credits, instructor) VALUES (?, ?, ?, ?)",
                SAMPLE_COURSES,
            )

        if cursor.execute("SELECT COUNT(*) FROM enrollments").fetchone()[0] == 0:
            cursor.executemany(
                "INSERT INTO enrollments (id, student_id, course_id, semester) VALUES (?, ?, ?, ?)",
                SAMPLE_ENROLLMENTS,
            )

        conn.commit()

    return resolved


def _seed_database(
    db_path: Path,
    ddl: str,
    seeds: list[tuple[str, str, list[tuple[object, ...]]]],
) -> Path:
    """Create tables from DDL and insert seed rows only when each table is empty."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path, read_only=False) as conn:
        cursor = conn.cursor()
        cursor.executescript(ddl)
        for table_name, insert_sql, rows in seeds:
            if cursor.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0] == 0:
                cursor.executemany(insert_sql, rows)
        conn.commit()
    return db_path


def initialize_ecommerce_database(db_path: str | Path | None = None) -> Path:
    """Initialize sample e-commerce database (customers, products, orders)."""
    target = resolve_db_path(db_path or (BASE_DIR / "database" / "ecommerce.db"))
    ddl = """
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            city TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(id) ON DELETE CASCADE,
            FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
        );
    """
    seeds: list[tuple[str, str, list[tuple[object, ...]]]] = [
        (
            "customers",
            "INSERT INTO customers (id, name, email, city) VALUES (?, ?, ?, ?)",
            [
                (1, "Arjun Mehta", "arjun@example.com", "Mumbai"),
                (2, "Neha Kapoor", "neha@example.com", "Delhi"),
                (3, "Vikram Joshi", "vikram@example.com", "Bengaluru"),
                (4, "Kavya Nair", "kavya@example.com", "Chennai"),
                (5, "Rahul Desai", "rahul@example.com", "Pune"),
            ],
        ),
        (
            "products",
            "INSERT INTO products (id, name, category, price, stock) VALUES (?, ?, ?, ?, ?)",
            [
                (1, "Mechanical Keyboard", "Electronics", 79.99, 25),
                (2, "Wireless Mouse", "Electronics", 34.50, 50),
                (3, "Standing Desk", "Furniture", 349.00, 10),
                (4, "USB-C Hub", "Accessories", 45.00, 40),
                (5, "Monitor Stand", "Furniture", 59.99, 18),
            ],
        ),
        (
            "orders",
            "INSERT INTO orders (id, customer_id, product_id, quantity, status) VALUES (?, ?, ?, ?, ?)",
            [
                (1, 1, 1, 1, "Delivered"),
                (2, 2, 2, 2, "Shipped"),
                (3, 3, 3, 1, "Processing"),
                (4, 4, 4, 3, "Delivered"),
                (5, 5, 5, 1, "Delivered"),
                (6, 1, 2, 1, "Shipped"),
            ],
        ),
    ]
    return _seed_database(target, ddl, seeds)


def initialize_library_database(db_path: str | Path | None = None) -> Path:
    """Initialize sample library database (authors, books, loans)."""
    target = resolve_db_path(db_path or (BASE_DIR / "database" / "library.db"))
    ddl = """
        CREATE TABLE IF NOT EXISTS authors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            country TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS books (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            author_id INTEGER NOT NULL,
            genre TEXT NOT NULL,
            published_year INTEGER NOT NULL,
            copies INTEGER NOT NULL,
            FOREIGN KEY (author_id) REFERENCES authors(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS loans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book_id INTEGER NOT NULL,
            borrower_name TEXT NOT NULL,
            loan_date TEXT NOT NULL,
            returned INTEGER NOT NULL,
            FOREIGN KEY (book_id) REFERENCES books(id) ON DELETE CASCADE
        );
    """
    seeds: list[tuple[str, str, list[tuple[object, ...]]]] = [
        (
            "authors",
            "INSERT INTO authors (id, name, country) VALUES (?, ?, ?)",
            [
                (1, "R. K. Narayan", "India"),
                (2, "Jane Austen", "United Kingdom"),
                (3, "George Orwell", "United Kingdom"),
                (4, "Isaac Asimov", "United States"),
                (5, "Haruki Murakami", "Japan"),
            ],
        ),
        (
            "books",
            "INSERT INTO books (id, title, author_id, genre, published_year, copies) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, "Malgudi Days", 1, "Fiction", 1943, 6),
                (2, "Pride and Prejudice", 2, "Classic", 1813, 4),
                (3, "1984", 3, "Dystopian", 1949, 8),
                (4, "Foundation", 4, "Sci-Fi", 1951, 5),
                (5, "Kafka on the Shore", 5, "Fiction", 2002, 3),
            ],
        ),
        (
            "loans",
            "INSERT INTO loans (id, book_id, borrower_name, loan_date, returned) VALUES (?, ?, ?, ?, ?)",
            [
                (1, 1, "Ananya", "2026-11-01", 1),
                (2, 3, "Rohan", "2026-11-12", 0),
                (3, 4, "Meera", "2026-11-18", 0),
                (4, 2, "Karthik", "2026-11-20", 1),
                (5, 5, "Diya", "2026-11-25", 0),
            ],
        ),
    ]
    return _seed_database(target, ddl, seeds)


def initialize_hospital_database(db_path: str | Path | None = None) -> Path:
    """Initialize sample hospital database (doctors, patients, appointments)."""
    target = resolve_db_path(db_path or (BASE_DIR / "database" / "hospital.db"))
    ddl = """
        CREATE TABLE IF NOT EXISTS doctors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            specialty TEXT NOT NULL,
            department TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            city TEXT NOT NULL,
            diagnosis TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            doctor_id INTEGER NOT NULL,
            visit_date TEXT NOT NULL,
            fee REAL NOT NULL,
            FOREIGN KEY (patient_id) REFERENCES patients(id) ON DELETE CASCADE,
            FOREIGN KEY (doctor_id) REFERENCES doctors(id) ON DELETE CASCADE
        );
    """
    seeds: list[tuple[str, str, list[tuple[object, ...]]]] = [
        (
            "doctors",
            "INSERT INTO doctors (id, name, specialty, department) VALUES (?, ?, ?, ?)",
            [
                (1, "Dr. S. Menon", "Cardiology", "Heart Care"),
                (2, "Dr. A. Kulkarni", "Neurology", "Neurosciences"),
                (3, "Dr. P. Iyer", "Pediatrics", "Child Care"),
                (4, "Dr. R. Verma", "Orthopedics", "Bone & Joint"),
            ],
        ),
        (
            "patients",
            "INSERT INTO patients (id, name, age, city, diagnosis) VALUES (?, ?, ?, ?, ?)",
            [
                (1, "Suresh Babu", 54, "Chennai", "Hypertension"),
                (2, "Lakshmi Devi", 42, "Bengaluru", "Migraine"),
                (3, "Aryan Singh", 12, "Hyderabad", "Seasonal Flu"),
                (4, "Pooja Sharma", 35, "Pune", "Knee Sprain"),
                (5, "Manoj Kumar", 61, "Chennai", "Arrhythmia"),
            ],
        ),
        (
            "appointments",
            "INSERT INTO appointments (id, patient_id, doctor_id, visit_date, fee) VALUES (?, ?, ?, ?, ?)",
            [
                (1, 1, 1, "2026-12-01", 800.0),
                (2, 2, 2, "2026-12-02", 950.0),
                (3, 3, 3, "2026-12-03", 500.0),
                (4, 4, 4, "2026-12-03", 700.0),
                (5, 5, 1, "2026-12-04", 800.0),
            ],
        ),
    ]
    return _seed_database(target, ddl, seeds)


def initialize_company_database(db_path: str | Path | None = None) -> Path:
    """Initialize sample company HR database (departments, employees)."""
    target = resolve_db_path(db_path or (BASE_DIR / "database" / "company.db"))
    ddl = """
        CREATE TABLE IF NOT EXISTS departments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            location TEXT NOT NULL,
            budget INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            role TEXT NOT NULL,
            salary INTEGER NOT NULL,
            department_id INTEGER NOT NULL,
            city TEXT NOT NULL,
            FOREIGN KEY (department_id) REFERENCES departments(id) ON DELETE CASCADE
        );
    """
    seeds: list[tuple[str, str, list[tuple[object, ...]]]] = [
        (
            "departments",
            "INSERT INTO departments (id, name, location, budget) VALUES (?, ?, ?, ?)",
            [
                (1, "Engineering", "Bengaluru", 1200000),
                (2, "Data Science", "Hyderabad", 900000),
                (3, "Product", "Mumbai", 750000),
                (4, "Operations", "Chennai", 600000),
            ],
        ),
        (
            "employees",
            "INSERT INTO employees (id, name, role, salary, department_id, city) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, "Aditi Rao", "Backend Engineer", 115000, 1, "Bengaluru"),
                (2, "Nikhil Sen", "ML Engineer", 125000, 2, "Hyderabad"),
                (3, "Shruti Nair", "Product Manager", 130000, 3, "Mumbai"),
                (4, "Deepak Verma", "DevOps Engineer", 110000, 1, "Bengaluru"),
                (5, "Tanvi Joshi", "Data Analyst", 95000, 2, "Pune"),
                (6, "Harish Krishnan", "Operations Lead", 90000, 4, "Chennai"),
            ],
        ),
    ]
    return _seed_database(target, ddl, seeds)


def initialize_all_sample_databases() -> list[Path]:
    """Initialize all bundled sample SQLite databases idempotently."""
    return [
        initialize_sample_database(DEFAULT_DB_PATH),
        initialize_ecommerce_database(),
        initialize_library_database(),
        initialize_hospital_database(),
        initialize_company_database(),
    ]


def list_available_databases() -> list[dict[str, str]]:
    """Return available .db/.sqlite files under the database directory."""
    db_dir = BASE_DIR / "database"
    if not db_dir.exists():
        return []
    items: list[dict[str, str]] = []
    for entry in sorted(db_dir.iterdir()):
        if entry.is_file() and entry.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
            items.append(
                {
                    "name": entry.name,
                    "path": str(entry.relative_to(BASE_DIR)).replace(os.sep, "/"),
                }
            )
    return items
