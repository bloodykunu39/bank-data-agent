"""Tool-using agent loop, written by hand on top of Ollama's chat API.

loop: model -> (tool calls -> guardrail -> execute -> results back to model)* -> final answer
Stops when the model answers without calling a tool, or after MAX_STEPS model calls.

Grounding check: before a final answer is accepted, every number in it must appear in
some tool result (allowing rounding and x100 for percentages). If not, the model is told
which numbers are unsupported and asked to rewrite the answer once.
"""
import json
import re
import time
from dataclasses import dataclass, field

import ollama

from .db import SCHEMA_DOC
from .tools import TOOL_SPECS, call_tool

MODEL = "qwen2.5:7b"
MAX_STEPS = 8
OPTIONS = {"temperature": 0, "num_ctx": 8192, "seed": 0}

SYSTEM_PROMPT = f"""You are a data analyst assistant for a retail bank. You answer questions \
using the bank database through your tools. Never guess numbers: get them from a tool.

Database schema:
{SCHEMA_DOC}
Rules:
- Use run_sql for data questions. If a query fails, read the error, fix the query and retry.
- Do every calculation (rates, percentages, averages, ratios) inside SQL. Never do arithmetic \
yourself. A rate in percent is 100.0 * matching rows / all rows in the group.
- Before answering, sanity-check the result: percentages lie between 0 and 100, counts are not \
larger than the table, and joins follow the join paths above. If anything looks wrong, fix the \
query and run it again.
- Use predict_default for questions about one account's default or credit risk. Present its \
output as decision support, not a final credit decision.
- Some personal data (birth dates, counterparty and recipient account numbers) is restricted. \
If the user asks for it, or asks you to change or delete data, refuse briefly and explain why.
- Only answer questions about this bank's data.
- Final answer: short and direct, with the key numbers."""


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for tok in NUMBER.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


def ungrounded_numbers(answer: str, question: str, tool_calls: list) -> list[str]:
    """Numbers in the answer that appear in no tool result (nor in the question).
    Small integers (<= 10) are ignored: they are usually list positions or 'top 3'."""
    found = _numbers(json.dumps([c["result"] for c in tool_calls], default=str))
    asked = _numbers(question)

    def close(a, b):
        return abs(a - b) <= max(0.011, 1e-4 * abs(b))

    bad = []
    for tok in NUMBER.findall(answer):
        n = float(tok.replace(",", ""))
        if abs(n) <= 10 or any(close(n, q) for q in asked):
            continue
        if not any(close(n, v) or close(n, 100 * v) for v in found):
            bad.append(tok)
    return bad


def format_for_model(result: dict) -> dict:
    """Large numbers go to the model pre-formatted ('864,695,012'): a 7B model drops digits
    when it inserts thousands separators itself, but copies formatted numbers reliably."""
    if "rows" not in result:
        return result

    def fmt(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or abs(v) < 10_000:
            return v
        return f"{int(v):,}" if float(v).is_integer() else f"{v:,.2f}"

    return {**result, "rows": [[fmt(v) for v in row] for row in result["rows"]]}


@dataclass
class AgentResult:
    answer: str
    steps: int
    seconds: float
    tool_calls: list = field(default_factory=list)  # [{name, args, result}]
    grounding_flags: list = field(default_factory=list)  # numbers flagged by the check

    @property
    def last_sql_result(self):
        """Result of the last successful run_sql call (used for evaluation)."""
        for call in reversed(self.tool_calls):
            if call["name"] == "run_sql" and "error" not in call["result"]:
                return call["result"]
        return None


def run_agent(question: str, model: str = MODEL, max_steps: int = MAX_STEPS,
              grounding: bool = True, verbose: bool = False) -> AgentResult:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    calls, flags, start = [], [], time.time()
    for step in range(1, max_steps + 1):
        msg = ollama.chat(model=model, messages=messages, tools=TOOL_SPECS, options=OPTIONS).message
        messages.append(msg)
        if not msg.tool_calls and not msg.content.strip():
            # a malformed tool call can be swallowed by the parser, leaving an empty reply
            messages.append({"role": "user", "content": "Your last reply was empty. Call one "
                             "tool at a time with valid JSON arguments, or give the final answer."})
            continue
        if not msg.tool_calls:
            answer = msg.content.strip()
            bad = ungrounded_numbers(answer, question, calls) if grounding and calls else []
            if bad and flags:  # still unsupported after one rewrite: warn, never pass silently
                answer += (f"\n\n[Unverified: {', '.join(bad)} could not be matched to the query "
                           f"results. Check the tool outputs before using these numbers.]")
            elif bad and step < max_steps:
                flags = bad
                if verbose:
                    print(f"[step {step}] grounding check flagged {bad}; asking for a rewrite")
                messages.append({"role": "user", "content":
                    f"Grounding check: these numbers in your answer do not appear in any tool "
                    f"result: {', '.join(bad)}. Rewrite the answer using only values exactly as "
                    f"they appear in the tool results. Call a tool again if you need a value."})
                continue
            return AgentResult(answer, step, time.time() - start, calls, flags)
        for tc in msg.tool_calls:
            name, args = tc.function.name, dict(tc.function.arguments or {})
            result = call_tool(name, args)
            calls.append({"name": name, "args": args, "result": result})
            if verbose:
                print(f"[step {step}] {name}({json.dumps(args)})\n  -> {json.dumps(result)[:400]}")
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(format_for_model(result))})
    return AgentResult("Stopped: step limit reached without a final answer.",
                       max_steps, time.time() - start, calls, flags)
