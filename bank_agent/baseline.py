"""Single-attempt text-to-SQL baseline: same model, same schema, same SQL-writing rules as the agent,
one query, no feedback."""
import os
import re
import time

import ollama

from .agent import MODEL, OPTIONS, RULE_CALC, RULE_JOINS, RULE_MEASURE
from .db import SCHEMA_DOC
from .tools import execute_sql

# BANK_BASELINE_RULES=0 leaves out the shared SQL rules (for comparison runs only).
_RULES = (f"Rules:\n{RULE_CALC}\n{RULE_MEASURE}\n{RULE_JOINS}\n\n"
          if os.environ.get("BANK_BASELINE_RULES", "1") != "0" else "")
PROMPT = f"""Write one DuckDB SQL query that answers the question.

Database schema:
{SCHEMA_DOC}
{_RULES}Return only the SQL inside a ```sql code block."""


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";")


def run_baseline(question: str, model: str = MODEL) -> dict:
    start = time.time()
    reply = ollama.chat(model=model, options=OPTIONS, messages=[
        {"role": "system", "content": PROMPT}, {"role": "user", "content": question}]).message.content
    sql = extract_sql(reply)
    return {"sql": sql, "result": execute_sql(sql), "seconds": time.time() - start}
