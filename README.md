# AI Database Query Assistant

A complete, locally runnable Natural Language to SQL (NL-to-SQL) web application built with **Python, Flask, SQLite, NLTK, and scikit-learn**. Users without SQL knowledge can ask questions in plain English, inspect the generated parameterized SQL, and view results safely in a responsive web interface.

## Main Features

- **Automatic Schema Discovery**: Inspects any SQLite database (`tables`, `columns`, `data types`, `primary keys`, `foreign keys`, and `row counts`) and handles empty databases gracefully.
- **Modular Offline NLP Pipeline**: Normalizes text, tokenizes, stems, and extracts keywords using NLTK (`TreebankWordTokenizer` and `PorterStemmer`) without requiring external corpus downloads or internet access.
- **Hybrid Intent Recognition**: Combines deterministic **rule-based matching** with a **scikit-learn TF-IDF + LogisticRegression classifier** across `SELECT`, `COUNT`, `AGGREGATE`, `INSERT`, `UPDATE`, and `DELETE` intents, clearly displaying the decision source and ML confidence.
- **Schema-Aware Entity Extraction**: Extracts tables (including singular/plural forms), columns, comparison operators (`=`, `!=`, `>`, `<`, `>=`, `<=`, `LIKE`), `WHERE` (`AND`/`OR`), `ORDER BY`, `LIMIT`, `GROUP BY`, `HAVING`, `JOIN` paths via foreign keys, and write payloads, asking for clarification when requests are ambiguous or reference missing tables.
- **Dynamic Parameterized SQL Generation**: Builds SQLite queries dynamically with `?` placeholders—never using hardcoded query outputs.
- **Dedicated SQL Validation & Safe Execution**: Separate validation layer checks table/column existence, enforces parameterization, blocks raw SQL/multi-statement/injection attempts, runs reads in SQLite `mode=ro`, requires explicit user confirmation before `INSERT`/`UPDATE`/`DELETE`, and executes writes inside transactions with rollback on error.
- **Query History & Statistics**: Tracks timestamps, questions, generated SQL, intent, execution status, and summary metrics, with clickable history items to reload queries.
- **Natural Language Summaries**: Reports results in plain English derived directly from actual query output.

## Technology Stack

- **Backend**: Python 3, Flask, SQLite (`sqlite3`)
- **NLP & ML**: NLTK, scikit-learn
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Testing**: pytest

## Project Structure

```text
task4/
├── app.py                  # Flask application and REST API endpoints
├── database.py             # SQLite connection management & sample DB initialization
├── schema_manager.py       # Automatic SQLite schema & foreign-key discovery
├── nlp_processor.py        # Text normalization, NLTK tokenization/stemming, safety checks
├── intent_classifier.py    # Rule-based + scikit-learn ML intent classification
├── entity_extractor.py     # Schema-aware extraction of tables, columns, filters, joins
├── sql_generator.py        # Dynamic parameterized SQLite query builder
├── sql_validator.py        # Dedicated SQL validation and safety enforcement
├── query_executor.py       # Read-only / transactional execution and NL response formatting
├── query_history.py        # Query history logging and summary statistics
├── requirements.txt        # External Python dependencies
├── README.md               # Project documentation
├── database/
│   └── sample.db           # Auto-initialized SQLite sample database
├── templates/
│   └── index.html          # Main web interface
├── static/
│   ├── css/
│   │   └── style.css       # Responsive workbench styling
│   └── js/
│       └── app.js          # Frontend interaction logic
└── tests/
    └── test_assistant.py   # Automated unit and integration tests
```

## Setup & Running on Windows PowerShell

### Prerequisites
- Python 3.10+ installed on Windows.

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 3. Initialize the Sample Database (Optional)

The application initializes `database/sample.db` automatically on startup without duplicating rows. You can also initialize it explicitly:

```powershell
python -c "from database import initialize_sample_database; print(initialize_sample_database())"
```

### 4. Start the Flask Application

```powershell
python app.py
```

Open your browser and navigate to `http://127.0.0.1:5000`.

### 5. Run Automated Tests

```powershell
python -m pytest -v
```

## Sample Database Schemas

The application ships with **5 auto-initialized SQLite sample databases** under `database/` (switchable directly from the **Database Schema** dropdown):

- **`database/sample.db`**: `students` (`id`, `name`, `age`, `grade`, `city`), `courses` (`id`, `name`, `credits`, `instructor`), `enrollments` (`id`, `student_id`, `course_id`, `semester`).
- **`database/ecommerce.db`**: `customers`, `products`, `orders`.
- **`database/library.db`**: `authors`, `books`, `loans`.
- **`database/hospital.db`**: `doctors`, `patients`, `appointments`.
- **`database/company.db`**: `departments`, `employees`.

You can also connect any compatible local `.db` or `.sqlite` file by entering its path in the **Database Schema** panel.

## Example Questions

- `Show all students`
- `Show student names and grades`
- `Find students from Chennai`
- `Find students older than 20`
- `Count all students`
- `Show the top 3 students`
- `Sort students by age`
- `Find the average student age`
- `Count students in each city`
- `Show students whose grade is A`
- `Show students enrolled in each course`

## Architecture Overview

1. **NLP Processor** normalizes the English input, tokenizes/stems with NLTK, and flags raw SQL or injection patterns.
2. **Intent Classifier** runs both rule-based matching and a scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline to classify the request into `SELECT`, `COUNT`, `AGGREGATE`, `INSERT`, `UPDATE`, or `DELETE`.
3. **Entity Extractor** maps tokens against the live `DatabaseSchema` (tables, columns, operators, `GROUP BY`, `HAVING`, `ORDER BY`, `LIMIT`, and foreign-key `JOIN` paths) or returns a clarification prompt.
4. **SQL Generator** builds a parameterized SQLite statement using `?` placeholders.
5. **SQL Validator** independently verifies schema references, parameter counts, forbidden keywords, and write-confirmation requirements.
6. **Query Executor** runs read queries in `mode=ro` and confirmed writes inside a `BEGIN`/`COMMIT`/`ROLLBACK` transaction, then formats a truthful natural language summary.

## Current Limitations & Future Improvements

- **Limitations**: Complex nested subqueries, multi-hop joins beyond a 1-hop bridge table, and ambiguous natural language without explicit column hints require user clarification.
- **Future Improvements**: Support for multi-hop graph joins, `BETWEEN` date-range parsing, CSV/JSON result export, and user-customizable training examples for domain-specific terminology.
