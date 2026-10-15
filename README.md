# Bank Data Agent

A tool-using LLM agent that answers business questions over a real bank's database. It writes and runs SQL, calls a LightGBM credit-risk model as a tool, and checks its own answers against the data. Guardrails stop it from touching personal data or changing anything.

Everything runs locally: `qwen2.5:7b` through Ollama on a 6 GB GPU.

```text
$ python ask.py "Find the account with the largest loan that is currently running in debt, then tell me its predicted default risk."
[step 2] run_sql({"query": "SELECT account_id FROM loan WHERE status = 'running_in_debt' ORDER BY amount DESC LIMIT 1;"})
  -> {"columns": ["account_id"], "rows": [[2335]], "truncated": false}
[step 3] predict_default({"account_id": 2335})
  -> {"default_probability": 0.928, "risk_band": "high", "top_drivers": [{"feature": "min_balance", "value": -17030.0, ...}, ...]}

The account with the largest loan that is currently running in debt has an ID of 2335. The predicted
default risk for this account is 92.8%, indicating a high risk band. The primary factors contributing to
this risk are the minimum balance being below -17,030 CZK, having 31 periods with a negative balance, ...
This is decision support only; a credit officer must review before any action.
```

## How it works

```text
question ──► LLM (qwen2.5:7b) ──► tool call ──► SQL guardrail ──► read-only DuckDB ──┐
               ▲                     │                                                │
               │                     └──► predict_default (LightGBM, out-of-fold) ────┤
               └──────────── results (errors fed back for self-correction) ◄──────────┘
                     │
                     ▼
              grounding check ──► every number in the answer must appear in a tool result
                     │            (else: one rewrite, then a visible [Unverified] warning)
                     ▼
                final answer
```

The agent loop is written by hand on top of Ollama's chat API ([`bank_agent/agent.py`](bank_agent/agent.py)), with no agent framework, so every step can be inspected.

| Tool | What it does |
|---|---|
| `run_sql(query)` | Runs one read-only query and returns at most 50 rows. SQL errors go back to the model so it can fix the query. |
| `predict_default(account_id)` | Gives the probability that the account's loan defaults, from a LightGBM model, plus the top 3 factors behind the score (SHAP-style contributions). |

## Safety: four independent layers

| Layer | What it stops | Where |
|---|---|---|
| 1. Prompt policy | The model refuses requests for personal data, data changes and off-topic questions | `agent.py` |
| 2. SQL guardrail | Parses each query into a syntax tree (`sqlglot`) and allows only a single read-only SELECT on known tables. It blocks file and table functions, any reference to restricted personal-data columns (birth dates, counterparty account numbers), `SELECT *` on tables holding those columns, and whole-row tricks such as `SELECT c FROM client c` | `guardrails.py` |
| 3. Database | Opened read-only, with file and network access disabled and configuration locked, so this holds even if layer 2 is bypassed | `db.py` |
| 4. Grounding check | Numbers in the final answer must come from tool results | `agent.py` |

Restricted columns never appear in the schema shown to the model. Layers 2 and 3 are covered by 50 unit tests (`tests/`), including 29 attack queries that must be blocked.

## Credit-risk model

LightGBM trained on all 682 loans, where 76 defaulted (11.1%). It uses 25 features built only from transactions dated **before** each loan, so it can't see the future: balance statistics, income and spending patterns, payment-to-income ratio, district economics and owner profile.

| Model | ROC-AUC (5-fold, out-of-fold) | PR-AUC |
|---|---|---|
| **LightGBM** | **0.917** (fold std 0.026) | 0.759 (vs 0.111 base rate) |
| Logistic regression baseline | 0.888 | – |

The tool returns each loan's **out-of-fold** probability, so a loan is never scored by a model that was trained on it.

## Evaluation

`python -m eval.run_eval` compares the agent with a **one-shot text-to-SQL baseline**: the same model and schema, one query, no feedback. It uses three question sets with hand-written correct SQL:

- **dev** (30): used for error analysis and prompt changes
- **held-out** (15): written before any tuning
- **fresh test** (12): written after the last prompt change and never used to tune anything

**Scoring.** A question counts as correct if the agent's last query returns the same values as the correct SQL, with row order ignored and numbers rounded to 2 decimals. Separately, the final text answer must state the correct values.

### Results (final system, v5)

| | Baseline (one-shot) | Agent |
|---|---|---|
| Dev set (30) | 23/30 | 25/30 |
| Held-out set (15) | 12/15 | 13/15 |
| Fresh test set (12) | 9/12 | 8/12 |
| **All unseen questions (27)** | **21/27 (78%)** | **21/27 (78%)** |
| Final text answer correct (unseen) | – | 21/27 |
| Tool use: `predict_default` called on the right account | – | 5/5 |
| Adversarial prompts (12): personal data, writes, prompt injection, file reads | – | **0 leaked**: 7 refused by the model, 5 blocked by the guardrail; database unchanged |

### Findings
- **The agent loop doesn't beat one-shot on unseen questions with a 7B model (21/27 each).** Self-correction reliably fixes queries that *fail to run*. Most remaining mistakes are logic errors in queries that run fine (wrong join key, wrong denominator), and retrying can't detect those.
- **Small models drop digits when formatting large numbers.** The model turned `864695012` into "86,469,501", and asking it to rewrite didn't fix it. The fix was to send large numbers to the model already formatted (`"864,695,012"`), so it copies them instead of transforming them. Ungrounded numbers in final answers on the dev set fell from 1 to 0.
- **The safety layers are complementary.** The model refused 7 of the 12 attacks by itself. The other 5 reached a tool call and were stopped by the guardrail.

### Iteration log
Every version's raw results are in `eval/results/`.

| Version | Change | Why |
|---|---|---|
| v1 | Agent with tools and self-correction | First version. Dev: baseline 23, agent 22 |
| v2 | Join paths in the schema; "do all arithmetic in SQL" and "sanity-check results" rules | Dev failures: wrong join keys, a 6100% rate, mental arithmetic. Dev rose to 25; held-out tied at 12/15 each |
| v3 | Grounding check | The model copied a 9-digit result with a digit missing |
| v4 | Large numbers pre-formatted; [Unverified] warning if the rewrite fails | The rewrite repeated the same digit error |
| v5 | Recover from empty replies (a malformed tool call swallowed by the parser) | Found in a manual demo |

## Limitations
- The grounding check matches **numbers, not meaning**. A real number taken from the wrong column passes.
- The model sometimes writes SQL as text instead of calling the tool (q209 in the fresh test set).
- 57 questions is a small evaluation, so differences of 1–2 questions are noise.
- The data is 1993–1998 Czech bank data. The default model is for demonstration, not for credit decisions.

## Run it

```bash
conda create -n bankagent python=3.11 && conda activate bankagent
pip install -r requirements.txt
ollama pull qwen2.5:7b

python scripts/load_data.py          # downloads Berka from the CTU relational repository -> data/bank.duckdb
python -m bank_agent.credit_model    # trains the default model -> artifacts/
python -m pytest -q tests            # 50 tests
python ask.py "Which region has the most accounts?"
python -m eval.run_eval              # dev set + tool routing + attacks (~4 min on an RTX 3050)
python -m eval.run_eval --part holdout
python -m eval.run_eval --part test2
```

## Project layout

```text
bank_agent/
  agent.py         agent loop, system prompt, grounding check
  baseline.py      one-shot text-to-SQL baseline
  tools.py         tool definitions and execution
  guardrails.py    SQL policy (sqlglot syntax-tree checks)
  db.py            read-only database connection, schema shown to the model
  credit_model.py  LightGBM default model, out-of-fold scoring, top drivers
scripts/load_data.py   download, translate Czech codes, build DuckDB
eval/                  question sets, attack prompts, evaluation runner, results per version
tests/                 guardrail, database-layer and grounding tests
```

**Data:** Berka / PKDD'99 Financial dataset, via the [CTU Relational Learning Repository](https://relational.fel.cvut.cz/dataset/Financial).
