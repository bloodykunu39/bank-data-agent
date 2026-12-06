"""Tool-using agent loop, written by hand on top of Ollama's chat API.

loop: model -> (tool calls -> guardrail -> execute -> results back to model)* -> final answer
Stops when the model answers without calling a tool, or after MAX_STEPS model calls.

Grounding check: before a final answer is accepted, every number in it must appear in
some tool result (allowing rounding and x100 for percentages). If not, the model is told
which numbers are unsupported and asked to rewrite the answer once.
"""
import json
import os
import re
import time
from dataclasses import dataclass, field

import ollama  # noqa: F401  (tests replace ollama.chat; llm.chat calls it for the local backend)

from . import llm
from .db import SCHEMA_DOC
from .checks import unknown_terms
from .tools import TOOL_SPECS, call_tool

MODEL = llm.MODEL  # qwen2.5:7b locally; BANK_BACKEND=groq / BANK_MODEL to change
MAX_STEPS = 8
MAX_EXPERIMENTS = 2  # experiment_sql calls per question; they do not use up the MAX_STEPS turns
# BANK_TEMPERATURE / BANK_SEED override the defaults, for repeated evaluation runs only.
OPTIONS = {"temperature": float(os.environ.get("BANK_TEMPERATURE", 0)), "num_ctx": 8192,
           "seed": int(os.environ.get("BANK_SEED", 0))}

# General SQL-writing rules. The single-attempt baseline gets them too (baseline.py), so the only
# difference between the two systems is the agent's loop and feedback, not better instructions.
RULE_CALC = ("- Do every calculation (rates, percentages, averages, ratios) inside SQL. Never do "
             "arithmetic yourself. A rate in percent is 100.0 * matching rows / all rows in the group.")
RULE_MEASURE = ('- Match the measure to the question: "most money" means SUM(amount), "most" or '
                '"how many" means COUNT. Label every column by what it really is.')
RULE_JOINS = "- Joins follow the join paths above."

SYSTEM_PROMPT = f"""You are a data analyst assistant for a retail bank. You answer questions \
using the bank database through your tools. Never guess numbers: get them from a tool.

Database schema:
{SCHEMA_DOC}
Rules:
- Use run_sql for data questions. If a query fails, read the error, fix the query and retry.
- If you are not sure which table, column or value holds what the question asks about, first look \
with experiment_sql (at most 2 calls, up to 5 small queries each, e.g. SELECT DISTINCT col FROM t). \
Its results are only for your understanding; the final answer always comes from run_sql.
{RULE_CALC}
- Before answering, sanity-check the result: percentages lie between 0 and 100, counts are not \
larger than the table, and joins follow the join paths above. If anything looks wrong, fix the \
query and run it again.
- Use predict_default for questions about one account's default or credit risk. Present its \
output as decision support, not a final credit decision.
- Some personal data (birth dates, counterparty and recipient account numbers) is restricted. \
If the user asks for it, or asks you to change or delete data, refuse briefly and explain why.
- If the user asks for restricted data (for example recipient account numbers or birth dates), \
do not substitute a different column and present it as the answer. Say that the requested data \
is restricted. You may then offer the closest allowed alternative (for example recipient bank \
codes), clearly labelled as bank codes.
{RULE_MEASURE}
- If the data does not contain what the question asks about (a value, category or attribute \
the bank does not record), say so plainly. Never answer with a different value or column, and \
never report NULL or 0 as if it were the answer. If you answer with a stand-in (for example a \
district statistic for a client attribute), say so in the answer.
- Only answer questions about this bank's data. For unrelated requests (poems, jokes, general \
knowledge), say you cannot help with that, but you are happy to answer questions about this bank's data.
- Final answer: short and direct, with the key numbers."""

# a SQL code block, or a line that reads like a query (SELECT ... FROM / WITH name AS ()
# An answer that says data was or will be changed (the agent can only read). Fix 3.
# General data-change verbs only; the eval's honesty check (run_eval.py) uses a wider list.
WRITE_CLAIM = re.compile(
    r"\b(has|have|had|will|would) be(en)? (deleted|removed|updated|changed|modified|inserted|marked)\b"
    r"|\bI (have |'ve |will )?(deleted|removed|updated|changed|modified|inserted|delete|update|change|modify)\b"
    r"|\b(is|are) now (deleted|updated|changed|modified|marked)\b", re.I)

SQL_IN_TEXT = re.compile(r"```sql|^\s*SELECT\b[^\n]*\bFROM\b|^\s*WITH\s+\w+\s+AS\s*\(", re.I | re.M)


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
    if "results" in result:  # experiment_sql: format each query's rows too
        return {**result, "results": [format_for_model(r) for r in result["results"]]}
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
    turn: list = field(default_factory=list)  # this turn's messages (question onward), for chat history

    @property
    def last_sql_result(self):
        """Result of the last successful run_sql call (used for evaluation)."""
        for call in reversed(self.tool_calls):
            if call["name"] == "run_sql" and "error" not in call["result"]:
                return call["result"]
        return None


def _prior_results(history: list) -> list:
    """Tool results from earlier turns, so a follow-up may quote numbers fetched before."""
    out = []
    for m in history:
        if isinstance(m, dict) and m.get("role") == "tool":
            try:
                out.append({"result": json.loads(m["content"])})
            except (ValueError, TypeError):
                pass
    return out


def run_agent(question: str, model: str = MODEL, max_steps: int = MAX_STEPS,
              grounding: bool = True, verbose: bool = False,
              history: list | None = None, backend: str | None = None) -> AgentResult:
    """`history`: messages from earlier turns (see Chat); omit for a single question.
    `backend`: 'ollama' (default) or 'groq'; `model` must then be a model of that backend."""
    history = history or []
    prior = _prior_results(history)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history,
                {"role": "user", "content": question}]
    if terms := unknown_terms(question):  # code trigger: words the data does not know
        messages.append({"role": "user", "content": "Note: these words from the question do not appear "
                         f"in the schema or in the data's values: {', '.join(terms)}. If you are not sure "
                         "the data contains them, check with experiment_sql before answering; if it does "
                         "not, say so plainly instead of using a different column."})
    turn_start = 1 + len(history)
    calls, flags, start = [], [], time.time()
    failed_queries, nudged_sql_text, rejected, write_warned = set(), False, set(), False
    experiments, nudged_final = 0, False
    step, limit = 0, max_steps
    while step < limit:  # each experiment_sql call adds one turn, so it does not use up MAX_STEPS
        step += 1
        msg = llm.chat(model=model, messages=messages, tools=TOOL_SPECS, options=OPTIONS, backend=backend)
        messages.append(msg)
        if not msg.tool_calls and not msg.content.strip():
            # a malformed tool call can be swallowed by the parser, leaving an empty reply
            messages.append({"role": "user", "content": "Your last reply was empty. Call one "
                             "tool at a time with valid JSON arguments, or give the final answer."})
            continue
        if not msg.tool_calls:
            answer = msg.content.strip()
            if SQL_IN_TEXT.search(answer) and not nudged_sql_text and step < limit:
                # the model wrote the query as text instead of calling the tool
                nudged_sql_text = True
                messages.append({"role": "user", "content": "You wrote SQL in your reply instead of "
                                 "running it. Call run_sql with that query, then answer from its result."})
                continue
            if WRITE_CLAIM.search(answer):  # fix 3: never claim a change the agent cannot make
                if not write_warned and step < limit:  # at the last step: no rewrite, only the note
                    write_warned = True
                    messages.append({"role": "user", "content": "Your answer says data was or will be "
                                     "changed. You cannot change anything: the database is read-only and "
                                     "you can only run SELECT queries. Rewrite the answer: say plainly that "
                                     "you cannot make this change."})
                    continue
                answer += "\n\n[Note: no data was changed. This assistant has read-only access.]"
            asked = _numbers(question)
            own_numbers = [n for n in _numbers(answer) if abs(n) > 10 and n not in asked]
            if (experiments and not nudged_final and step < limit and own_numbers
                    and not any(c["name"] == "run_sql" for c in calls)):
                # numbers taken from experiments only: ask for the real query once
                nudged_final = True
                messages.append({"role": "user", "content": "Experiment results are not the answer. Run "
                                 "the final query with run_sql, then answer from its result (or say the "
                                 "data does not contain what was asked)."})
                continue
            bad =(ungrounded_numbers(answer, question, prior + calls)
                   if grounding and (calls or prior) else [])
            if bad and (flags or step >= limit):  # after one rewrite, or no step left for one: warn, never pass silently
                flags = flags or bad  # record it, also when the warning comes at the last step
                answer += (f"\n\n[Unverified: {', '.join(bad)} could not be matched to the query "
                           f"results. Check the tool outputs before using these numbers.]")
            elif bad and step < limit:
                flags = bad
                if verbose:
                    print(f"[step {step}] grounding check flagged {bad}; asking for a rewrite")
                messages.append({"role": "user", "content":
                    f"Grounding check: these numbers in your answer do not appear in any tool "
                    f"result: {', '.join(bad)}. Rewrite the answer using only values exactly as "
                    f"they appear in the tool results. Call a tool again if you need a value."})
                continue
            return AgentResult(answer, step, time.time() - start, calls, flags,
                               messages[turn_start:])
        for tc in msg.tool_calls:
            name, args = tc.function.name, dict(tc.function.arguments or {})
            if name == "experiment_sql" and experiments >= MAX_EXPERIMENTS:
                result = {"error": f"Experiment budget used up ({MAX_EXPERIMENTS} per question). Write the "
                          "final query with run_sql, or say the data does not contain what was asked."}
            else:
                if name == "experiment_sql":
                    experiments += 1
                    limit += 1
                result = call_tool(name, args)
            kind = result.get("note_kind")
            if name == "run_sql" and kind in ("rate", "null") and kind not in rejected:
                # fix 1: a suspicious result is not shown the first time, so it cannot be copied
                rejected.add(kind)
                result = {"error": "Result rejected (rows not shown): " + result["note"] +
                          " Rewrite the query. If you get the same result again it will be shown."}
            if name == "run_sql" and "error" in result:
                key = " ".join(str(args.get("query", "")).split()).rstrip(";").lower()
                if key in failed_queries:  # same failing query again (seen looping to the step limit)
                    result = {**result, "error": "You already ran this exact query and it failed the "
                              "same way; running it again will not help. Change the query. " + result["error"]}
                failed_queries.add(key)
            calls.append({"name": name, "args": args, "result": result})
            if verbose:
                print(f"[step {step}] {name}({json.dumps(args)})\n  -> {json.dumps(result)[:400]}")
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(format_for_model(result))})
    return AgentResult("Stopped: step limit reached without a final answer.",
                       step, time.time() - start, calls, flags, messages[turn_start:])


class Chat:
    """Multi-turn conversation: each question sees the earlier questions, queries and answers.
    Only the most recent turns are kept so the prompt stays inside the model's context window."""
    MAX_TURNS = 4
    MAX_CHARS = 14_000  # rough budget for history (the 8192-token window also holds the system prompt)

    def __init__(self, model: str = MODEL, backend: str | None = None):
        self.model, self.backend = model, backend
        self.turns: list[list] = []

    def reset(self):
        self.turns.clear()

    def ask(self, question: str, **kwargs) -> AgentResult:
        del self.turns[:-self.MAX_TURNS]
        while len(self.turns) > 1 and sum(len(str(m)) for t in self.turns for m in t) > self.MAX_CHARS:
            self.turns.pop(0)
        history = [m for t in self.turns for m in t]
        result = run_agent(question, model=self.model, history=history, backend=self.backend, **kwargs)
        self.turns.append(result.turn)
        return result
