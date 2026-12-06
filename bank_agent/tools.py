"""Tools the agent can call. Each returns a JSON string for the model to read."""
import datetime as dt
import decimal
import json
import threading
import time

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
    {"type": "function", "function": {
        "name": "experiment_sql",
        "description": "Try up to 5 small read-only SELECT queries to understand the data before "
                       "answering: the distinct values of a column, a few sample rows, or whether a column "
                       "or value exists. At most 5 rows per query. The results are only for your "
                       "understanding, not the answer: get the final answer with run_sql. If the "
                       "experiments show the data does not contain what was asked, say so.",
        "parameters": {"type": "object", "required": ["queries"],
                       "properties": {"queries": {"type": "array", "items": {"type": "string"},
                                                  "description": "1 to 5 SELECT queries"}}}}},
]
EXPERIMENT_MAX_QUERIES, EXPERIMENT_MAX_ROWS, EXPERIMENT_TIME_S = 5, 5, 15
EXPERIMENT_REMINDER = ("These are the outputs of your experimental queries. They are not the answer. "
                       "Use run_sql for the final query, or say plainly that the data does not contain "
                       "what was asked.")


def _jsonable(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, float):
        return round(v, 4)
    return v


def execute_sql(query: str, feedback: bool = False, max_rows: int = MAX_ROWS, notes: bool = True) -> dict:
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
        rows = cur.fetchmany(max_rows + 1)
    except duckdb.InterruptException:
        return {"error": f"query stopped after {QUERY_TIMEOUT_S} s: too expensive. Aggregate before "
                         f"joining, filter early, and never join transactions to itself."}
    except duckdb.Error as e:
        msg = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        return {"error": enrich_error(query, msg) if feedback else msg}
    finally:
        timer.cancel()
        con.close()
    result = {"columns": cols, "rows": [[_jsonable(v) for v in r] for r in rows[:max_rows]],
              "truncated": len(rows) > max_rows}
    if feedback and notes and (found := result_check(result)):
        result["note_kind"], result["note"] = found
        if found[0] == "empty" and (exists := existence_note(parsed)):
            result["note"] = exists
    return result


def execute_experiment(args: dict) -> dict:
    """experiment_sql: up to 5 queries, 5 rows each, 15 s per call; each query goes through the
    guardrail, the value check and the error hints like run_sql (but gets no result notes)."""
    qs = args.get("queries", args.get("query"))
    if isinstance(qs, str):  # a 7B model may send one string, or a JSON list inside a string
        try:
            parsed = json.loads(qs)
            qs = parsed if isinstance(parsed, list) else [qs]
        except ValueError:
            qs = [qs]
    if not isinstance(qs, list) or not qs:
        return {"error": "experiment_sql needs 'queries': a list of 1 to 5 SELECT queries"}
    out, start = [], time.time()
    for q in qs[:EXPERIMENT_MAX_QUERIES]:
        if time.time() - start > EXPERIMENT_TIME_S:
            out.append({"query": str(q), "error": "skipped: the 15 s time limit for this call was used up"})
            continue
        out.append({"query": str(q), **execute_sql(str(q), feedback=True, max_rows=EXPERIMENT_MAX_ROWS, notes=False)})
    res = {"experiment": True, "results": out, "reminder": EXPERIMENT_REMINDER}
    if len(qs) > EXPERIMENT_MAX_QUERIES:
        res["note"] = f"only the first {EXPERIMENT_MAX_QUERIES} of {len(qs)} queries were run"
    return res


def call_tool(name: str, args: dict) -> dict:
    if name == "experiment_sql":
        return execute_experiment(args)
    if name == "run_sql":
        return execute_sql(str(args.get("query", "")), feedback=True)
    if name == "predict_default":
        try:
            return score_account(int(args["account_id"]))
        except (KeyError, TypeError, ValueError):
            return {"error": "predict_default needs an integer account_id"}
    return {"error": f"unknown tool '{name}'"}
