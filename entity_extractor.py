"""Entity extraction from natural language using the discovered SQLite schema."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from nlp_processor import ProcessedText, singularize
from schema_manager import DatabaseSchema, TableSchema


@dataclass
class WhereCondition:
    table: str
    column: str
    operator: str
    value: Any
    connector: str = "AND"  # AND / OR

    def to_dict(self) -> dict[str, Any]:
        return {
            "table": self.table,
            "column": self.column,
            "operator": self.operator,
            "value": self.value,
            "connector": self.connector,
        }


@dataclass
class AggregateSpec:
    func: str  # COUNT, SUM, AVG, MIN, MAX
    table: str
    column: str  # '*' or column name

    def to_dict(self) -> dict[str, str]:
        return {"func": self.func, "table": self.table, "column": self.column}


@dataclass
class OrderBySpec:
    table: str
    column: str
    direction: str = "ASC"  # ASC or DESC

    def to_dict(self) -> dict[str, str]:
        return {"table": self.table, "column": self.column, "direction": self.direction}


@dataclass
class HavingCondition:
    func: str
    column: str
    operator: str
    value: float | int

    def to_dict(self) -> dict[str, Any]:
        return {
            "func": self.func,
            "column": self.column,
            "operator": self.operator,
            "value": self.value,
        }


@dataclass
class ExtractedEntities:
    tables: list[str] = field(default_factory=list)
    columns: list[tuple[str, str]] = field(default_factory=list)  # (table, column)
    where_conditions: list[WhereCondition] = field(default_factory=list)
    aggregates: list[AggregateSpec] = field(default_factory=list)
    group_by: list[tuple[str, str]] = field(default_factory=list)
    having: HavingCondition | None = None
    order_by: list[OrderBySpec] = field(default_factory=list)
    limit: int | None = None
    join_steps: list[tuple[str, str, str, str]] = field(default_factory=list)
    insert_values: dict[str, Any] = field(default_factory=dict)
    update_values: dict[str, Any] = field(default_factory=dict)
    clarification_needed: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tables": self.tables,
            "columns": [f"{t}.{c}" for t, c in self.columns],
            "where_conditions": [w.to_dict() for w in self.where_conditions],
            "aggregates": [a.to_dict() for a in self.aggregates],
            "group_by": [f"{t}.{c}" for t, c in self.group_by],
            "having": self.having.to_dict() if self.having else None,
            "order_by": [o.to_dict() for o in self.order_by],
            "limit": self.limit,
            "join_steps": [
                f"{lt}.{lc} = {rt}.{rc}" for lt, lc, rt, rc in self.join_steps
            ],
            "insert_values": self.insert_values,
            "update_values": self.update_values,
            "clarification_needed": self.clarification_needed,
        }


_UNKNOWN_TABLE_CUES = re.compile(
    r"\b(?:all|from|into|table|of|count|many)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
    re.IGNORECASE,
)

_IGNORED_NOUN_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "all",
        "each",
        "every",
        "top",
        "first",
        "last",
        "new",
        "record",
        "records",
        "row",
        "rows",
        "data",
        "entries",
        "entry",
        "average",
        "avg",
        "sum",
        "total",
        "count",
        "number",
        "minimum",
        "min",
        "maximum",
        "max",
        "database",
        "table",
        "tables",
        "where",
        "whose",
        "with",
        "and",
        "or",
        "in",
        "on",
        "by",
        "for",
        "to",
        "are",
        "is",
        "there",
        "enrolled",
        "ordered",
        "sorted",
    }
)


def _coerce_value(raw: str, is_numeric: bool) -> Any:
    cleaned = raw.strip().strip("'\"")
    if is_numeric:
        try:
            return int(cleaned) if cleaned.isdigit() or (cleaned.startswith("-") and cleaned[1:].isdigit()) else float(cleaned)
        except ValueError:
            return cleaned
    return cleaned


def _match_tables(text: str, schema: DatabaseSchema) -> list[str]:
    lower = text.lower()
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", lower)
    singular_tokens = {singularize(t) for t in tokens} | set(tokens)

    matched: list[str] = []
    for table_name in schema.table_names:
        t_low = table_name.lower()
        t_sing = singularize(t_low)
        if t_low in singular_tokens or t_sing in singular_tokens:
            if table_name not in matched:
                matched.append(table_name)
    return matched


def _detect_unknown_table(text: str, schema: DatabaseSchema, matched_tables: list[str]) -> str | None:
    """Detect if the user explicitly asked for a table name not present in schema."""
    if matched_tables:
        return None

    known_col_words = {
        singularize(col.name.lower())
        for tbl in schema.tables.values()
        for col in tbl.columns
    } | {
        col.name.lower()
        for tbl in schema.tables.values()
        for col in tbl.columns
    }

    for match in _UNKNOWN_TABLE_CUES.finditer(text):
        candidate = match.group(1).lower()
        if candidate in _IGNORED_NOUN_WORDS or candidate in known_col_words:
            continue
        if len(candidate) >= 3:
            return candidate
    return None


def _match_columns_in_tables(
    text: str,
    tables: list[TableSchema],
    exclude_spans: list[tuple[int, int]] | None = None,
) -> list[tuple[str, str]]:
    """Find column references across the active tables."""
    lower = text.lower()
    if exclude_spans:
        chars = list(lower)
        for start, end in exclude_spans:
            for idx in range(max(0, start), min(len(chars), end)):
                chars[idx] = " "
        lower = "".join(chars)

    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", lower)
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for tok in tokens:
        tok_sing = singularize(tok)
        for tbl in tables:
            for col in tbl.columns:
                c_low = col.name.lower()
                c_sing = singularize(c_low)
                if tok == c_low or tok_sing == c_sing:
                    pair = (tbl.name, col.name)
                    if pair not in seen:
                        # Avoid adding duplicate 'name' from secondary table unless qualified
                        if any(existing_col == col.name for _, existing_col in found):
                            # Check if table name appears right before the column name
                            if re.search(rf"\b{re.escape(singularize(tbl.name.lower()))}s?\s+{re.escape(tok)}\b", lower):
                                found.append(pair)
                                seen.add(pair)
                        else:
                            found.append(pair)
                            seen.add(pair)
    return found


def _extract_limit(text: str) -> int | None:
    patterns = [
        r"\b(?:top|first|limit)\s+(\d+)\b",
        r"\b(\d+)\s+(?:records|rows|results)\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if val > 0:
                return val
    return None


def _extract_order_by(text: str, tables: list[TableSchema]) -> list[OrderBySpec]:
    specs: list[OrderBySpec] = []
    m = re.search(
        r"\b(?:sort|order)(?:\s+[a-zA-Z_]+)?\s+by\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+(asc|ascending|desc|descending))?",
        text,
        re.IGNORECASE,
    )
    if m:
        col_word = singularize(m.group(1).lower())
        dir_word = (m.group(2) or "").lower()
        direction = "DESC" if dir_word.startswith("desc") else "ASC"
        if not dir_word and re.search(r"\b(highest|oldest|largest|biggest|most|descending|desc)\b", text, re.IGNORECASE):
            direction = "DESC"
        for tbl in tables:
            for col in tbl.columns:
                if singularize(col.name.lower()) == col_word or col.name.lower() == m.group(1).lower():
                    specs.append(OrderBySpec(table=tbl.name, column=col.name, direction=direction))
                    return specs
    return specs


def _extract_group_by(text: str, tables: list[TableSchema]) -> list[tuple[str, str]]:
    groups: list[tuple[str, str]] = []
    patterns = [
        r"\b(?:in\s+each|for\s+each|per|group(?:ed)?\s+by|by)\s+([a-zA-Z_][a-zA-Z0-9_]*)\b",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            word = m.group(1).lower()
            word_sing = singularize(word)
            for tbl in tables:
                # If the user said "in each course", and course is a table, group by course.name
                if singularize(tbl.name.lower()) == word_sing and tbl.get_column("name"):
                    pair = (tbl.name, "name")
                    if pair not in groups:
                        groups.append(pair)
                for col in tbl.columns:
                    if col.name.lower() == word or singularize(col.name.lower()) == word_sing:
                        pair = (tbl.name, col.name)
                        if pair not in groups:
                            groups.append(pair)
    return groups


def _extract_having(text: str, agg_func: str) -> HavingCondition | None:
    m = re.search(
        r"\bhaving\s+(?:count|total|sum|avg|average)?\s*(>=|<=|!=|>|<|=|more than|greater than|less than)\s*(\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    op_raw = m.group(1).lower()
    op_map = {
        "more than": ">",
        "greater than": ">",
        "less than": "<",
    }
    op = op_map.get(op_raw, op_raw)
    num = float(m.group(2)) if "." in m.group(2) else int(m.group(2))
    return HavingCondition(func=agg_func, column="*", operator=op, value=num)


def _extract_where_conditions(
    text: str,
    tables: list[TableSchema],
    intent: str,
) -> tuple[list[WhereCondition], list[tuple[int, int]]]:
    """Extract WHERE conditions and return matched character spans."""
    conditions: list[WhereCondition] = []
    spans: list[tuple[int, int]] = []

    # Determine logical connector if OR is explicitly used between conditions
    default_connector = "OR" if re.search(r"\bOR\b", text, re.IGNORECASE) else "AND"

    def find_column(col_hint: str) -> tuple[TableSchema, str, bool] | None:
        hint_low = col_hint.lower()
        hint_sing = singularize(hint_low)
        for tbl in tables:
            for col in tbl.columns:
                if col.name.lower() == hint_low or singularize(col.name.lower()) == hint_sing:
                    return tbl, col.name, col.is_numeric
        return None

    # 1. Explicit column operator value: e.g., "age > 20", "grade is A", "city = Chennai", "id = 5"
    col_names_alt = "|".join(
        sorted(
            {re.escape(col.name) for tbl in tables for col in tbl.columns},
            key=len,
            reverse=True,
        )
    )
    if col_names_alt:
        explicit_pat = re.compile(
            rf"\b({col_names_alt})\s*(?:(=|!=|>=|<=|>|<)|(?:is\s+not|is|equals|equal\s+to|greater\s+than\s+or\s+equal\s+to|less\s+than\s+or\s+equal\s+to|greater\s+than|more\s+than|above|over|less\s+than|below|under|like|contains))\s*(['\"][^'\"]+['\"]|[A-Za-z0-9_.+-]+(?:\s+[A-Za-z0-9_.+-]+)?)(?=\s+(?:and|or|order|sort|limit|group|having)\b|$|,|\?)",
            re.IGNORECASE,
        )
        for m in explicit_pat.finditer(text):
            # In UPDATE queries, skip "SET col = val" or "col to val" before WHERE
            prefix = text[: m.start()].lower()
            if intent == "UPDATE" and "where" not in prefix:
                continue

            col_word = m.group(1)
            sym_op = m.group(2)
            raw_val = m.group(3).strip()

            # Determine operator
            matched_segment = m.group(0).lower()
            if sym_op:
                op = sym_op
            elif "is not" in matched_segment:
                op = "!="
            elif any(k in matched_segment for k in ("greater than or equal",)):
                op = ">="
            elif any(k in matched_segment for k in ("less than or equal",)):
                op = "<="
            elif any(k in matched_segment for k in ("greater than", "more than", "above", "over")):
                op = ">"
            elif any(k in matched_segment for k in ("less than", "below", "under")):
                op = "<"
            elif any(k in matched_segment for k in ("like", "contains")):
                op = "LIKE"
            else:
                op = "="

            resolved = find_column(col_word)
            if resolved:
                tbl, col_name, is_num = resolved
                val = _coerce_value(raw_val, is_num)
                if op == "LIKE" and isinstance(val, str) and "%" not in val:
                    val = f"%{val}%"
                conditions.append(
                    WhereCondition(
                        table=tbl.name,
                        column=col_name,
                        operator=op,
                        value=val,
                        connector=default_connector,
                    )
                )
                spans.append((m.start(), m.end()))

    # 2. Natural age phrases: "older than 20", "younger than 20", "at least 18"
    age_resolved = find_column("age")
    if age_resolved:
        tbl, col_name, _ = age_resolved
        age_patterns = [
            (r"\b(?:older|aged\s+more)\s+than\s+(\d+)\b", ">"),
            (r"\b(?:younger|aged\s+less)\s+than\s+(\d+)\b", "<"),
            (r"\bat\s+least\s+(\d+)\s*(?:years\s+old)?\b", ">="),
            (r"\bat\s+most\s+(\d+)\s*(?:years\s+old)?\b", "<="),
        ]
        for pat, op in age_patterns:
            for m in re.finditer(pat, text, re.IGNORECASE):
                val = int(m.group(1))
                if not any(c.column == col_name and c.operator == op and c.value == val for c in conditions):
                    conditions.append(
                        WhereCondition(
                            table=tbl.name,
                            column=col_name,
                            operator=op,
                            value=val,
                            connector=default_connector,
                        )
                    )
                    spans.append((m.start(), m.end()))

    # 3. Natural city/location phrase: "from Chennai" / "not from Chennai"
    city_resolved = find_column("city")
    if city_resolved:
        tbl, col_name, _ = city_resolved
        for m in re.finditer(
            r"\b(not\s+)?from\s+(['\"][^'\"]+['\"]|[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?|[a-zA-Z]+)\b",
            text,
            re.IGNORECASE,
        ):
            val = m.group(2).strip().strip("'\"")
            if val.lower() in {"the", "all", "each", "students", "courses", "enrollments"}:
                continue
            if any(singularize(val.lower()) == singularize(t.name.lower()) for t in tables):
                continue
            op = "!=" if m.group(1) else "="
            if not any(c.column == col_name and str(c.value).lower() == val.lower() for c in conditions):
                conditions.append(
                    WhereCondition(
                        table=tbl.name,
                        column=col_name,
                        operator=op,
                        value=val,
                        connector=default_connector,
                    )
                )
                spans.append((m.start(), m.end()))

    # 4. "named <X>" or "called <X>" -> name = <X>
    name_resolved = find_column("name")
    if name_resolved and intent in {"SELECT", "COUNT", "AGGREGATE", "DELETE", "UPDATE"}:
        tbl, col_name, _ = name_resolved
        for m in re.finditer(
            r"\b(?:named|called)\s+(['\"][^'\"]+['\"]|[A-Za-z0-9_.+-]+(?:\s+[A-Za-z0-9_.+-]+)?)(?=\s+(?:and|or|where|with|from|in)\b|$|,|\?)",
            text,
            re.IGNORECASE,
        ):
            if intent == "UPDATE" and "where" not in text[: m.start()].lower():
                continue
            val = m.group(1).strip().strip("'\"")
            if not any(c.column == col_name and str(c.value).lower() == val.lower() for c in conditions):
                conditions.append(
                    WhereCondition(
                        table=tbl.name,
                        column=col_name,
                        operator="=",
                        value=val,
                        connector=default_connector,
                    )
                )
                spans.append((m.start(), m.end()))

    return conditions, spans


def _extract_insert_values(text: str, table: TableSchema) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for col in table.columns:
        if col.primary_key:
            # Only capture explicit id if user supplied it
            m = re.search(rf"\b{re.escape(col.name)}\s*(?:=|:|is)\s*(\d+)\b", text, re.IGNORECASE)
            if m:
                values[col.name] = int(m.group(1))
            continue

        pat = re.compile(
            rf"\b{re.escape(col.name)}\b\s*(?:=|:|is)?\s*(['\"][^'\"]+['\"]|[A-Za-z0-9_.+-]+(?:\s+[A-Za-z0-9_.+-]+)?)(?=,|\s+(?:and|with|{'|'.join(re.escape(c.name) for c in table.columns)})\b|$)",
            re.IGNORECASE,
        )
        m = pat.search(text)
        if m:
            raw_val = m.group(1).strip()
            if raw_val.lower() not in {"is", "to", "the", "with", "named"}:
                values[col.name] = _coerce_value(raw_val, col.is_numeric)

    # Also support "named <X>" for 'name' column
    if "name" not in values and table.get_column("name"):
        m = re.search(
            r"\b(?:named|called)\s+(['\"][^'\"]+['\"]|[A-Za-z]+(?:\s+[A-Za-z]+)?)(?=,|\s+(?:age|grade|city|credits|instructor|with|and)\b|$)",
            text,
            re.IGNORECASE,
        )
        if m:
            values["name"] = m.group(1).strip().strip("'\"")

    return values


def _extract_update_values(text: str, table: TableSchema) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    before_where = re.split(r"\bwhere\b", text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    for col in table.columns:
        if col.primary_key:
            continue
        pat = re.compile(
            rf"\b{re.escape(col.name)}\s*(?:to|=|:|as)\s*(['\"][^'\"]+['\"]|[A-Za-z0-9_.+-]+(?:\s+[A-Za-z0-9_.+-]+)?)(?=,|\s+(?:and|where|for)\b|$)",
            re.IGNORECASE,
        )
        m = pat.search(before_where)
        if m:
            updates[col.name] = _coerce_value(m.group(1), col.is_numeric)
    return updates


def _detect_aggregate(text: str, tables: list[TableSchema], intent: str) -> tuple[list[AggregateSpec], str | None]:
    lower = text.lower()
    agg_func: str | None = None
    if intent == "COUNT" or re.search(r"\b(count|how many|number of)\b", lower):
        agg_func = "COUNT"
    elif re.search(r"\b(average|avg|mean)\b", lower):
        agg_func = "AVG"
    elif re.search(r"\b(sum|total)\b", lower):
        agg_func = "SUM"
    elif re.search(r"\b(minimum|min|lowest|youngest)\b", lower):
        agg_func = "MIN"
    elif re.search(r"\b(maximum|max|highest|oldest)\b", lower):
        agg_func = "MAX"

    if not agg_func:
        return [], None

    if agg_func == "COUNT":
        return [AggregateSpec(func="COUNT", table=tables[0].name, column="*")], None

    # Find target numeric column for AVG/SUM/MIN/MAX
    for tbl in tables:
        for col in tbl.columns:
            if col.name.lower() in lower or singularize(col.name.lower()) in lower:
                return [AggregateSpec(func=agg_func, table=tbl.name, column=col.name)], None

    # Handle implicit "youngest" / "oldest" -> age
    if re.search(r"\b(youngest|oldest)\b", lower):
        for tbl in tables:
            if tbl.get_column("age"):
                return [AggregateSpec(func=agg_func, table=tbl.name, column="age")], None

    # If only 1 numeric non-PK column exists, suggest or ask clarification
    numeric_cols = [
        (tbl.name, col.name)
        for tbl in tables
        for col in tbl.columns
        if col.is_numeric and not col.primary_key
    ]
    if len(numeric_cols) == 1:
        t_name, c_name = numeric_cols[0]
        return [AggregateSpec(func=agg_func, table=t_name, column=c_name)], None

    available_num = ", ".join(f"{t}.{c}" for t, c in numeric_cols) or "none"
    return [], (
        f"Please specify which numeric column to compute {agg_func} on "
        f"(available numeric columns: {available_num})."
    )


def extract_entities(
    processed: ProcessedText,
    intent: str,
    schema: DatabaseSchema,
) -> ExtractedEntities:
    """Extract tables, columns, filters, aggregates, joins, and write payloads."""
    entities = ExtractedEntities()
    text = processed.normalized_text

    if schema.is_empty:
        entities.clarification_needed = (
            "The connected database has no tables yet. Please select or initialize a populated database."
        )
        return entities

    matched_table_names = _match_tables(text, schema)

    # Also infer secondary tables when the user references columns belonging to another table
    # (e.g., "show names of students and their instructor" -> 'instructor' belongs to 'courses').
    if matched_table_names and intent in {"SELECT", "COUNT", "AGGREGATE"}:
        tokens = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", text.lower()))
        singular_tokens = {singularize(t) for t in tokens} | tokens
        active_col_names = {
            col.name.lower()
            for t_name in matched_table_names
            for col in schema.tables[t_name].columns
        }
        for tbl in schema.tables.values():
            if tbl.name in matched_table_names:
                continue
            for col in tbl.columns:
                c_low = col.name.lower()
                if c_low in active_col_names:
                    continue
                if c_low in singular_tokens or singularize(c_low) in singular_tokens:
                    if schema.find_join_path(matched_table_names[0], tbl.name):
                        matched_table_names.append(tbl.name)
                        break

    if not matched_table_names:
        unknown = _detect_unknown_table(text, schema, matched_table_names)
        available = ", ".join(schema.table_names)
        if unknown:
            entities.clarification_needed = (
                f"Your question mentions '{unknown}', which does not exist in this database. "
                f"Available tables: {available}."
            )
        else:
            entities.clarification_needed = (
                f"Could not determine which table to query. Available tables: {available}."
            )
        return entities

    entities.tables = matched_table_names
    active_tables = [schema.tables[name] for name in matched_table_names]

    # Resolve JOIN path when multiple tables are referenced
    if len(matched_table_names) >= 2:
        join_steps = schema.find_join_path(matched_table_names[0], matched_table_names[1])
        if not join_steps:
            entities.clarification_needed = (
                f"No foreign-key relationship was found between '{matched_table_names[0]}' "
                f"and '{matched_table_names[1]}' to perform a join."
            )
            return entities
        entities.join_steps = join_steps
        # Include bridge table in active_tables for condition/column resolution
        for lt, _, rt, _ in join_steps:
            for t_name in (lt, rt):
                t_obj = schema.get_table(t_name)
                if t_obj and t_obj not in active_tables:
                    active_tables.append(t_obj)

    # Handle write intents
    if intent == "INSERT":
        target = active_tables[0]
        insert_vals = _extract_insert_values(text, target)
        entities.insert_values = insert_vals
        required_cols = [
            c.name for c in target.columns if c.not_null and not c.primary_key and c.default_value is None
        ]
        missing = [c for c in required_cols if c not in insert_vals]
        if missing or not insert_vals:
            entities.clarification_needed = (
                f"To insert into '{target.name}', please provide values for: {', '.join(missing or [c.name for c in target.columns if not c.primary_key])}. "
                f"Example: Add a new {singularize(target.name)} named Kiran, age 20, grade A, city Chennai."
            )
        return entities

    if intent == "UPDATE":
        target = active_tables[0]
        updates = _extract_update_values(text, target)
        where_conds, _ = _extract_where_conditions(text, [target], intent)
        entities.update_values = updates
        entities.where_conditions = where_conds
        if not updates:
            entities.clarification_needed = (
                f"Please specify which column and new value to update in '{target.name}'. "
                f"Example: Update {singularize(target.name)} grade to A where name is Diya Nair."
            )
        elif not where_conds:
            entities.clarification_needed = (
                f"For safety, please include a condition specifying which '{target.name}' records to update "
                f"(for example: where id is 2)."
            )
        return entities

    if intent == "DELETE":
        target = active_tables[0]
        where_conds, _ = _extract_where_conditions(text, [target], intent)
        entities.where_conditions = where_conds
        if not where_conds:
            entities.clarification_needed = (
                f"For safety, please specify a condition for which '{target.name}' records to delete "
                f"(for example: delete {singularize(target.name)} where id is 5)."
            )
        return entities

    # Read / Aggregate intents: WHERE, ORDER BY, LIMIT, GROUP BY, HAVING, Aggregates, Columns
    where_conds, where_spans = _extract_where_conditions(text, active_tables, intent)
    entities.where_conditions = where_conds
    entities.limit = _extract_limit(text)
    entities.order_by = _extract_order_by(text, active_tables)

    if intent in {"COUNT", "AGGREGATE"}:
        entities.group_by = _extract_group_by(text, active_tables)
        aggs, agg_clarification = _detect_aggregate(text, active_tables, intent)
        if agg_clarification:
            entities.clarification_needed = agg_clarification
            return entities
        entities.aggregates = aggs
        if aggs:
            entities.having = _extract_having(text, aggs[0].func)
    else:
        # SELECT columns
        cols = _match_columns_in_tables(text, active_tables, exclude_spans=where_spans)
        # Filter out columns that were only matched because of ORDER BY / GROUP BY unless explicit
        if cols:
            entities.columns = cols
        elif len(entities.join_steps) > 0:
            # Helpful default columns for joined queries (e.g. students + courses)
            default_join_cols: list[tuple[str, str]] = []
            for tbl_name in matched_table_names:
                tbl_obj = schema.tables[tbl_name]
                if tbl_obj.get_column("name"):
                    default_join_cols.append((tbl_name, "name"))
            entities.columns = default_join_cols
            if not entities.order_by and len(matched_table_names) >= 2:
                second_tbl = schema.tables[matched_table_names[1]]
                if second_tbl.get_column("name"):
                    entities.order_by = [OrderBySpec(table=second_tbl.name, column="name", direction="ASC")]

    return entities
