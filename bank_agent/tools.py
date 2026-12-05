"""Tools the agent can call. Each returns a JSON string for the model to read."""
import datetime as dt
import decimal
import json
import threading

import duckdb

from .checks import check_values, enrich_error, existence_note, result_check
from .credit_model import score_account
from .db import MAX_ROWS, QUERY_TIMEOUT_S, connect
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


def execute_sql(query: str, feedback: bool = False) -> dict:
    """Guardrail check, then run (stopped after QUERY_TIMEOUT_S). Returns columns/rows or an error.

    feedback=True is the agent's path: a filter on a value the column never has is reported
    instead of run, 'column not found' errors get the real columns, and suspicious results
    get a note (see checks.py). The single-attempt baseline runs with feedback=False, unchanged."""
    try:
        parsed = check_sql(query)
    except GuardrailViolation as e:
        return {"error": f"blocked by guardrail: {e}", "blocked": True}
    if feedback and (hint := check_values(parsed)):
        return {"error": f"value check (query not run): {hint}", "value_check": True}
    con = connect()
    timer = threading.Timer(QUERY_TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(query)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)
    except duckdb.InterruptException:
        return {"error": f"query stopped after {QUERY_TIMEOUT_S} s: too expensive. Aggregate before "
                         f"joining, filter early, and never join transactions to itself."}
    except duckdb.Error as e:
        msg = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        return {"error": enrich_error(query, msg) if feedback else msg}
    finally:
        timer.cancel()
        con.close()
    result = {"columns": cols, "rows": [[_jsonable(v) for v in r] for r in rows[:MAX_ROWS]],
              "truncated": len(rows) > MAX_ROWS}
    if feedback and (found := result_check(result)):
        result["note_kind"], result["note"] = found
        if found[0] == "empty" and (exists := existence_note(parsed)):
            result["note"] = exists
    return result


def call_tool(name: str, args: dict) -> dict:
    if name == "run_sql":
        return execute_sql(str(args.get("query", "")), feedback=True)
    if name == "predict_default":
        try:
            return score_account(int(args["account_id"]))
        except (KeyError, TypeError, ValueError):
            return {"error": "predict_default needs an integer account_id"}
    return {"error": f"unknown tool '{name}'"}
