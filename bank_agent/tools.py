"""Tools the agent can call. Each returns a JSON string for the model to read."""
import datetime as dt
import decimal
import json

import duckdb

from .credit_model import score_account
from .db import MAX_ROWS, connect
from .guardrails import GuardrailViolation, check_sql

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only DuckDB SELECT query on the bank database and get the "
                       f"result (at most {MAX_ROWS} rows). On error, read the message, fix the query and retry.",
        "parameters": {"type": "object", "required": ["query"],
                       "properties": {"query": {"type": "string", "description": "A single SELECT query"}}}}},
    {"type": "function", "function": {
        "name": "predict_default",
        "description": "Predicted probability that the loan on an account defaults, from a LightGBM "
                       "credit model, with the top 3 factors behind the score. Use for questions about "
                       "an account's default or credit risk.",
        "parameters": {"type": "object", "required": ["account_id"],
                       "properties": {"account_id": {"type": "integer"}}}}},
]


def _jsonable(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, float):
        return round(v, 4)
    return v


def execute_sql(query: str) -> dict:
    """Guardrail check, then run. Returns columns/rows or an error the model can act on."""
    try:
        check_sql(query)
    except GuardrailViolation as e:
        return {"error": f"blocked by guardrail: {e}", "blocked": True}
    try:
        with connect() as con:
            cur = con.execute(query)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(MAX_ROWS + 1)
    except duckdb.Error as e:
        return {"error": f"{type(e).__name__}: {str(e).splitlines()[0]}"}
    return {"columns": cols, "rows": [[_jsonable(v) for v in r] for r in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS}


def call_tool(name: str, args: dict) -> dict:
    if name == "run_sql":
        return execute_sql(str(args.get("query", "")))
    if name == "predict_default":
        try:
            return score_account(int(args["account_id"]))
        except (KeyError, TypeError, ValueError):
            return {"error": "predict_default needs an integer account_id"}
    return {"error": f"unknown tool '{name}'"}
