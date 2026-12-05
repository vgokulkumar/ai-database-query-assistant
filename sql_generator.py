"""Dynamic parameterized SQL query generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from entity_extractor import ExtractedEntities
from schema_manager import DatabaseSchema


@dataclass
class GeneratedSQL:
    sql: str
    params: list[Any] = field(default_factory=list)
    operation: str = "SELECT"  # SELECT, INSERT, UPDATE, DELETE
    referenced_tables: list[str] = field(default_factory=list)
    referenced_columns: list[tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sql": self.sql,
            "params": self.params,
            "operation": self.operation,
            "referenced_tables": self.referenced_tables,
        }


def _quote_ident(name: str) -> str:
    return f'"{name.replace(chr(34), chr(34) * 2)}"'


def _qualify(table: str, column: str, use_table_prefix: bool) -> str:
    if column == "*":
        return "*"
    if use_table_prefix:
        return f"{_quote_ident(table)}.{_quote_ident(column)}"
    return _quote_ident(column)


def generate_sql(
    intent: str,
    entities: ExtractedEntities,
    schema: DatabaseSchema,
) -> GeneratedSQL:
    """Generate a parameterized SQLite query from parsed intent and entities."""
    if not entities.tables:
        raise ValueError("Cannot generate SQL without a target table.")

    primary_table = entities.tables[0]
    has_join = len(entities.join_steps) > 0
    referenced_tables = list(dict.fromkeys(entities.tables))
    for lt, _, rt, _ in entities.join_steps:
        for t in (lt, rt):
            if t not in referenced_tables:
                referenced_tables.append(t)

    referenced_columns: list[tuple[str, str]] = []
    params: list[Any] = []

    if intent == "INSERT":
        cols = list(entities.insert_values.keys())
        vals = [entities.insert_values[c] for c in cols]
        col_list = ", ".join(_quote_ident(c) for c in cols)
        placeholders = ", ".join("?" for _ in cols)
        sql = f"INSERT INTO {_quote_ident(primary_table)} ({col_list}) VALUES ({placeholders});"
        for c in cols:
            referenced_columns.append((primary_table, c))
        return GeneratedSQL(
            sql=sql,
            params=vals,
            operation="INSERT",
            referenced_tables=[primary_table],
            referenced_columns=referenced_columns,
        )

    if intent == "UPDATE":
        set_clauses: list[str] = []
        for col, val in entities.update_values.items():
            set_clauses.append(f"{_quote_ident(col)} = ?")
            params.append(val)
            referenced_columns.append((primary_table, col))

        where_sql, where_params, where_cols = _build_where(entities, use_table_prefix=False)
        params.extend(where_params)
        referenced_columns.extend(where_cols)
        sql = f"UPDATE {_quote_ident(primary_table)} SET {', '.join(set_clauses)}{where_sql};"
        return GeneratedSQL(
            sql=sql,
            params=params,
            operation="UPDATE",
            referenced_tables=[primary_table],
            referenced_columns=referenced_columns,
        )

    if intent == "DELETE":
        where_sql, where_params, where_cols = _build_where(entities, use_table_prefix=False)
        params.extend(where_params)
        referenced_columns.extend(where_cols)
        sql = f"DELETE FROM {_quote_ident(primary_table)}{where_sql};"
        return GeneratedSQL(
            sql=sql,
            params=params,
            operation="DELETE",
            referenced_tables=[primary_table],
            referenced_columns=referenced_columns,
        )

    # SELECT / COUNT / AGGREGATE
    select_parts: list[str] = []

    # Include GROUP BY columns first in SELECT
    for g_tbl, g_col in entities.group_by:
        select_parts.append(_qualify(g_tbl, g_col, has_join))
        referenced_columns.append((g_tbl, g_col))

    if entities.aggregates:
        for agg in entities.aggregates:
            if agg.column == "*":
                alias = "total_count"
                select_parts.append(f"COUNT(*) AS {_quote_ident(alias)}")
            else:
                col_expr = _qualify(agg.table, agg.column, has_join)
                alias = f"{agg.func.lower()}_{agg.column}"
                select_parts.append(f"{agg.func}({col_expr}) AS {_quote_ident(alias)}")
                referenced_columns.append((agg.table, agg.column))
    elif entities.columns:
        col_name_counts: dict[str, int] = {}
        for _, c in entities.columns:
            col_name_counts[c] = col_name_counts.get(c, 0) + 1
        for c_tbl, c_col in entities.columns:
            if (c_tbl, c_col) in entities.group_by:
                continue
            expr = _qualify(c_tbl, c_col, has_join)
            if has_join and col_name_counts[c_col] > 1:
                expr = f"{expr} AS {_quote_ident(f'{c_tbl}_{c_col}')}"
            select_parts.append(expr)
            referenced_columns.append((c_tbl, c_col))
    else:
        select_parts.append("*")

    # FROM + JOIN
    from_clause = f"FROM {_quote_ident(primary_table)}"
    if has_join:
        joined = {primary_table}
        join_clauses: list[str] = []
        for lt, lc, rt, rc in entities.join_steps:
            if rt not in joined:
                join_clauses.append(
                    f"INNER JOIN {_quote_ident(rt)} ON "
                    f"{_quote_ident(lt)}.{_quote_ident(lc)} = {_quote_ident(rt)}.{_quote_ident(rc)}"
                )
                joined.add(rt)
            elif lt not in joined:
                join_clauses.append(
                    f"INNER JOIN {_quote_ident(lt)} ON "
                    f"{_quote_ident(lt)}.{_quote_ident(lc)} = {_quote_ident(rt)}.{_quote_ident(rc)}"
                )
                joined.add(lt)
            referenced_columns.append((lt, lc))
            referenced_columns.append((rt, rc))
        if join_clauses:
            from_clause = f"{from_clause} {' '.join(join_clauses)}"

    where_sql, where_params, where_cols = _build_where(entities, use_table_prefix=has_join)
    params.extend(where_params)
    referenced_columns.extend(where_cols)

    group_sql = ""
    if entities.group_by:
        grp_exprs = [_qualify(gt, gc, has_join) for gt, gc in entities.group_by]
        group_sql = f" GROUP BY {', '.join(grp_exprs)}"

    having_sql = ""
    if entities.having and entities.group_by:
        h = entities.having
        target_expr = "*" if h.column == "*" else _quote_ident(h.column)
        having_sql = f" HAVING {h.func}({target_expr}) {h.operator} ?"
        params.append(h.value)

    order_sql = ""
    if entities.order_by:
        ord_exprs = [
            f"{_qualify(o.table, o.column, has_join)} {o.direction}"
            for o in entities.order_by
        ]
        order_sql = f" ORDER BY {', '.join(ord_exprs)}"
        for o in entities.order_by:
            referenced_columns.append((o.table, o.column))

    limit_sql = ""
    if entities.limit is not None:
        limit_sql = " LIMIT ?"
        params.append(int(entities.limit))

    sql = f"SELECT {', '.join(select_parts)} {from_clause}{where_sql}{group_sql}{having_sql}{order_sql}{limit_sql};"
    return GeneratedSQL(
        sql=sql,
        params=params,
        operation="SELECT",
        referenced_tables=referenced_tables,
        referenced_columns=referenced_columns,
    )


def _build_where(
    entities: ExtractedEntities,
    use_table_prefix: bool,
) -> tuple[str, list[Any], list[tuple[str, str]]]:
    if not entities.where_conditions:
        return "", [], []

    clauses: list[str] = []
    params: list[Any] = []
    cols: list[tuple[str, str]] = []

    for idx, cond in enumerate(entities.where_conditions):
        col_expr = _qualify(cond.table, cond.column, use_table_prefix)
        if cond.operator in {"=", "!="} and isinstance(cond.value, str):
            clause = f"{col_expr} {cond.operator} ? COLLATE NOCASE"
        else:
            clause = f"{col_expr} {cond.operator} ?"

        if idx == 0:
            clauses.append(clause)
        else:
            clauses.append(f"{cond.connector} {clause}")

        params.append(cond.value)
        cols.append((cond.table, cond.column))

    return f" WHERE {' '.join(clauses)}", params, cols
