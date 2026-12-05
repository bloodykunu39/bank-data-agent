"""Static checks on LLM-generated SQL before it reaches the database.

Policy:
  1. exactly one read-only query (SELECT / WITH / UNION ...)
  2. only known warehouse tables (or CTEs defined in the same query)
  3. no table functions or file readers (read_csv, glob, ...)
  4. restricted PII columns can never be referenced, selected via *, or leaked
     through whole-row references such as `SELECT c FROM client c`
  5. no positional column references (`SELECT #3 FROM client`): they select a column
     without naming it, so rule 4 could not see which column it is
"""
import sqlglot
from sqlglot import exp

from .db import RESTRICTED_COLUMNS

ALLOWED_TABLES = {"account", "card", "client", "disposition", "district", "loan",
                  "payment_order", "transactions"}
RESTRICTED = {c for cols in RESTRICTED_COLUMNS.values() for c in cols}
BLOCKED_FUNCTIONS = {"read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
                     "read_text", "read_blob", "glob", "query", "query_table", "columns",
                     "getenv", "current_setting"}
WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
               exp.Merge, exp.Command, exp.Copy, exp.Set, exp.Use, exp.Pragma)


class GuardrailViolation(ValueError):
    pass


def check_sql(sql: str) -> exp.Expression:
    """Return the parsed query if it passes every rule, else raise GuardrailViolation."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardrailViolation(f"could not parse SQL: {str(e).splitlines()[0]}")
    if len(statements) != 1:
        raise GuardrailViolation("exactly one SQL statement is allowed")
    query = statements[0]

    if not isinstance(query, exp.Query) or any(isinstance(n, WRITE_NODES) for n in query.walk()):
        raise GuardrailViolation("only read-only SELECT queries are allowed")

    cte_names = {cte.alias_or_name.lower() for cte in query.find_all(exp.CTE)}
    restricted_aliases = set()
    for table in query.find_all(exp.Table):
        name = table.name.lower()
        if not name or not isinstance(table.this, exp.Identifier):
            raise GuardrailViolation("table functions are not allowed")
        if name not in ALLOWED_TABLES and name not in cte_names:
            raise GuardrailViolation(f"unknown table '{name}'")
        if name in RESTRICTED_COLUMNS:
            restricted_aliases |= {name, table.alias_or_name.lower()}

    for func in query.find_all(exp.Func):
        fname = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if fname in BLOCKED_FUNCTIONS:
            raise GuardrailViolation(f"function '{fname}' is not allowed")

    if any(True for _ in query.find_all(exp.PositionalColumn)):
        raise GuardrailViolation("positional column references (#n) are not allowed; name the column")

    for col in query.find_all(exp.Column):
        name = col.name.lower()
        if name in RESTRICTED:
            raise GuardrailViolation(f"column '{name}' is restricted personal data")
        if not col.table and name in restricted_aliases:
            raise GuardrailViolation(f"whole-row reference to '{name}' is not allowed")

    if restricted_aliases:
        for star in query.find_all(exp.Star):
            if not isinstance(star.parent, exp.Count):
                raise GuardrailViolation(
                    "SELECT * is not allowed on tables with restricted columns; list columns explicitly")
    return query
