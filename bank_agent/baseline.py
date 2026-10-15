"""One-shot text-to-SQL baseline: same model, same schema, one query, no feedback."""
import re
import time

import ollama

from .agent import MODEL, OPTIONS
from .db import SCHEMA_DOC
from .tools import execute_sql

PROMPT = f"""Write one DuckDB SQL query that answers the question.

Database schema:
{SCHEMA_DOC}
Return only the SQL inside a ```sql code block."""


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";")


def run_baseline(question: str, model: str = MODEL) -> dict:
    start = time.time()
    reply = ollama.chat(model=model, options=OPTIONS, messages=[
        {"role": "system", "content": PROMPT}, {"role": "user", "content": question}]).message.content
    sql = extract_sql(reply)
    return {"sql": sql, "result": execute_sql(sql), "seconds": time.time() - start}
