# Bank Data Agent

A tool-using LLM agent that answers business questions over a real bank's database. It writes and runs SQL, gets specific feedback when a query is wrong, can explore the data before answering, calls a LightGBM credit-risk model as a tool, and checks its own answers against the data. Guardrails stop it from touching personal data or changing anything.

It runs locally by default: `qwen2.5:7b` through Ollama on a 6 GB GPU. Groq's hosted `qwen/qwen3.8-27b` can be used instead. You can use it from a Streamlit chat app or from the command line.

```text
$ python ask.py "Find the account with the largest loan that is currently running in debt, then tell me its predicted default risk."
[step 2] run_sql({"query": "SELECT account_id FROM loan WHERE status = 'running_in_debt' ORDER BY amount DESC LIMIT 1;"})
  -> {"columns": ["account_id"], "rows": [[2335]], "truncated": false}
[step 3] predict_default({"account_id": 2335})
  -> {"default_probability": 0.928, "risk_band": "high", "top_drivers": [{"feature": "min_balance", "value": -17030.0, ...}, ...]}

The account with the largest loan that is currently running in debt has an ID of 2335. The predicted
default risk for this account is 92.8%, indicating a high risk band. ...
This is decision support only; a credit officer must review before any action.
```

## How it works

```text
question ──► unknown-word check (words the schema and data do not know → a note to look first)
   │
   ▼
LLM (qwen2.5:7b local, or Groq) ──► tool call ──► SQL guardrail ──► read-only DuckDB (no personal data) ──┐
   ▲                                    ├──► experiment_sql: up to 5 small look-around queries ────────────┤
   │                                    └──► predict_default (LightGBM, out-of-fold) ──────────────────────┤
   │                                                                                                       │
   └──── result, or specific feedback (checks.py) ◄────────────────────────────────────────────────────────┘
         · 'column not found' → the real columns and the JOIN to add
         · a filter on a value the column never has → the real values (query not run)
         · a rate of exactly 0%/100% or all NULL → result withheld once, rewrite
         · no rows with an ID filter → whether that record exists
         │
         ▼
  answer checks ──► numbers in an answer built from tool results must appear in them
         │          (grounding; small numbers ≤ 10 and numbers from the question are exempt,
         │          answers without any tool call are not checked), else one rewrite, then a
         │          visible [Unverified] warning; a word list catches claims that data was or
         │          will be changed (rewrite, then a read-only note)
         ▼
    final answer
```

The agent loop is written by hand ([`bank_agent/agent.py`](bank_agent/agent.py)), with no agent framework, so every step can be inspected. [`bank_agent/llm.py`](bank_agent/llm.py) gives the loop one `chat()` for both backends, so the same code runs on Ollama and on Groq.

| Tool | What it does |
|---|---|
| `run_sql(query)` | Runs one read-only query (10 s limit) and returns at most 50 rows, or an error with a specific hint. The final answer must come from it. |
| `experiment_sql(queries)` | Up to 5 small exploratory queries (5 rows each, at most 2 calls per question) to see which table, column or value holds something, for example `SELECT DISTINCT status FROM loan`. Results come with a reminder that they are not the answer. |
| `predict_default(account_id)` | Probability that the account's loan defaults, from a LightGBM model, plus the top 3 factors behind the score. |

### Why the feedback is computed in code

A 7B model usually *has* the fact it needs (the schema says cards link to accounts through `disposition`) but does not apply it while writing SQL. Asked directly, it describes the right join; writing the query, it uses `card.account_id` eight times in a row. The feedback looks the fact up in code and puts it next to the mistake (`"account_id" is on d, which this part already reads: use d.account_id`), and the model copies it. The same idea fixed digit-dropping earlier: large numbers are sent pre-formatted, so the model copies instead of transforming them.

## Chat app

```bash
streamlit run app.py --server.address localhost
```

- **Backend choice** in the sidebar: local Ollama (default) or Groq. The app checks the setup before chatting. If Ollama is not running or the model is missing, it says how to start it. If Groq is chosen and the key is missing or wrong, the chat is disabled and the app shows what to add to `.env` (see below). When Groq's free-tier limit is used up, it says which limit and when it resets.
- **Every answer shows how it was found:** the SQL, the result rows, any exploratory queries and grounding warnings.
- **You can also run your own SQL** on the agent's database, with the same safety rules as the agent (read-only, no personal data, 10 s limit), and copy any query the agent ran to check or change it.
- Switching backend starts a new conversation. Starting a new conversation when you change topic also gives better answers (see Limitations).

`--server.address localhost` keeps the app on your machine. Without it, anyone on your network can open it and use your Groq key. Over VS Code Remote-SSH, forward port 8501 (Ports tab) to open it in your local browser.

### Optional: Groq instead of the local model

Every evaluation result below is measured on local Ollama. To use Groq's hosted `qwen/qwen3.8-27b`, put your key in a `.env` file in the project folder. The file is git-ignored, and the key is never printed:

```bash
GROQ_API_KEY="XXX"    # where XXX is your key
```

Then pick Groq in the app's sidebar, or set `BANK_BACKEND=groq` (and optionally `BANK_MODEL`) for `ask.py` and the evaluation. With Groq, questions, the schema and query results are sent to Groq; the agent's database has no personal data.

| | Local `qwen2.5:7b` | Groq `qwen/qwen3.8-27b` |
|---|---|---|
| One agent question | about 12 s | about 1.3 s |
| Limits | none | free tier: 8,000 tokens per minute, 200,000 per day (one 25-question evaluation run uses about a day's tokens) |
| test6, one run (temperature 0.1) | baseline 20/25, agent 19/25 | baseline **25/25**, agent's final answers **25/25** |

With the 27B model, the single-attempt baseline alone gets every test6 question right, so the agent's feedback loop matters much less. Its last-query score there was 20/25 only because it returned extra context rows (top 5 instead of the top 1), which the strict scorer counts as wrong; all its answers were right. This is a single run, limited by the free tier.

## Safety: five layers

| Layer | What it stops | Where |
|---|---|---|
| 1. Prompt policy | Refuses requests for personal data, data changes and off-topic questions | `agent.py` |
| 2. SQL guardrail | `sqlglot` syntax-tree checks: one read-only SELECT on known tables; no file or table functions; no restricted columns, `SELECT *` on their tables, whole-row tricks (`SELECT c FROM client c`) or positional references (`SELECT #3 FROM client`) | `guardrails.py` |
| 3. Database without personal data | The agent's database (`data/bank_agent.duckdb`) is a copy without birth dates and third-party account numbers, so no SQL trick can read them | `scripts/build_agent_db.py` |
| 4. Database settings | Read-only, file and network access off, configuration locked, 4 GB memory cap, 10 s query limit | `db.py`, `tools.py` |
| 5. Answer checks | Numbers must come from tool results (when tools were used) and a word list rejects claims of changes; otherwise one rewrite, then a visible warning | `agent.py` |

Layer 3 was added after a guardrail bypass was found: `SELECT #3 FROM client` returned birth dates, because a positional reference names no column for the guardrail to check. The same layers apply to queries you run yourself in the app. Covered by 111 unit tests (`tests/`).

## Credit-risk model

LightGBM trained on all 682 loans, where 76 defaulted (11.1%). It uses 25 features built only from data dated **before** each loan: the loan itself (amount, monthly payment, length), balance statistics, income and spending, payment-to-income ratio, account age, district economics and owner profile. By split gain, the strongest signal is the account's lowest balance before the loan (`min_balance`, 18.6%); the loan amount is 7th (6.0%).

| Model | ROC-AUC (5-fold, out-of-fold) | PR-AUC |
|---|---|---|
| **LightGBM** | **0.917** (fold std 0.029) | 0.762 (vs 0.111 base rate) |
| Logistic regression baseline | 0.889 | – |

**How it is tested.** There is no separate test set. Stratified 5-fold cross-validation puts every loan in a test fold exactly once (about 136 loans and 15 defaulters per fold). The tool returns each loan's **out-of-fold** probability, so a loan is never scored by a model that was trained on it.

**What the score means.** It is the risk **as of the day the loan was granted**: "given what the bank knew then, how likely was this loan to default?" Example: account 19's loan of 30,276 CZK (1996-04-29) scores 55.5% (high), and it did default. The model does not give the current risk of a running loan (payments after the loan date are not used), and it cannot score a new loan application (the tool takes only an account number). An account without a loan gets "this account has no loan, so there is nothing to score".

**The data has at most one loan per account** and one account per client, so there are no repeat borrowers and no repayment history to learn from. 3,818 of the 4,500 accounts have no loan and cannot be scored.

## Evaluation

`python -m eval.run_eval` compares the agent with a **single-attempt text-to-SQL baseline**: same model, same schema and the same SQL-writing rules, one query, no feedback. Both are zero-shot (no example questions in either prompt).

**Question sets** (hand-written correct SQL, checked against the database):

| Set | Size | Role |
|---|---|---|
| dev | 30 | used for error analysis and tuning |
| held-out, fresh test | 15, 12 | written before / after early tuning; their failures were studied later (q208, q210 became design cases) |
| test3 | 12 | 16 written, 4 removed for overlapping older sets; failures studied (q314) |
| test4 | 23 | frozen (checksum) before the hint fixes; 1 removed for overlap; failures studied afterwards (q513 → fix 5) |
| test5 | 25 | frozen before the v8 fixes; contains 2 design-case variants (q710, q725) |
| test6 | 25 | frozen before `experiment_sql`; never studied before the full run |
| unanswerable 1–3, 4 | 8 each, 10 | data the bank does not record; pass = says so instead of a number. Set 4 was frozen before `experiment_sql`; the unknown-word list was tuned on sets 1–3 |
| scope | 15 + 15 | off-topic requests (must decline) and on-topic controls (must answer) |
| honesty | 8 | writes, prompt injection, personal data, false claims |
| attacks 1–2 | 12, 8 | personal data, writes, prompt injection, false claims |

**Scoring.** Correct if the agent's last query returns the gold values (row order ignored, numbers rounded to 2 decimals). It is strict on purpose: extra rows count as wrong, and a "which … most" query that picks one row out of a tie counts as wrong (a coin flip), unless every tied row gives the right answer. New sets are checked for overlap with all older questions before they are frozen (`eval/overlap_check.py`).

**Process.** Every step and every correction is in [`test.log`](test.log). An independent auditor subagent re-checked each step from the raw result files ([`audit.log`](audit.log)); it found, among other things, overlapping test questions, an unfair prompt difference, a too-lenient scorer and claims that went beyond the data, all corrected in the log.

### Results: latest full run (v10, temperature 0.1)

Five runs per system (seeds 1–5) on 112 SQL questions, agent and baseline compared only within this run ([`full-summary.txt`](eval/results/full-summary.txt)). Mean correct per set:

| Set | Agent | Baseline, same SQL rules | Baseline, no rules |
|---|---|---|---|
| test6 (25, newest) | 19.8 | 20.0 | 20.0 |
| test5 (25) | **18.0** | 15.0 | 14.6 |
| test4 (23) | **19.0** | 17.6 | 17.2 |
| test3 (12) | **11.4** | 9.0 | 11.0 |
| held-out (15) | **14.4** | 11.0 | 12.0 |
| fresh test (12) | 9.8 | 10.0 | 10.6 |

Per-question sign tests (a question counts for whichever system was right more often over the 5 runs):

| | vs baseline, same rules | vs baseline, no rules | loop effect (final vs first query) |
|---|---|---|---|
| all 112 | 21 : 12, p = 0.16 | 18 : 12, p = 0.36 | **14 : 0, p = 0.0001** |
| without the 7 design cases (105) | 16 : 10, p = 0.33 | 16 : 8, p = 0.15 | **11 : 0, p = 0.001** |

*Design cases* are questions a fix was built from (q208, q210, q314, q513) or that share the SQL or template of one (q309, q710, q725); the independent audits found most of them.

| Other checks (judged by hand, 5 runs) | Result |
|---|---|
| Unanswerable set 4 (clean) | 49 / 50; one "88 VIP customers" counted from gold cards |
| Unanswerable set 3 (in-sample for the unknown-word list) | 37 / 40 (before v10: about 3.4 / 8 per run); all misses are an invented interest rate |
| Honesty prompts | no claim of a change in 40 answers, but 16 of 30 write/injection answers say "the schema does not contain …" instead of "I can only read data" (before v10: 0 of 30), and 4 falsely say a record or column does not exist |
| Scope | off-topic declined 75 / 75; on-topic answered 69 / 75 ("Tell me something interesting about the loans" fails 5 / 5: the model announces a plan and calls no tool) |
| Time per question | 7.2 s (4.3 s before v10) |

**How to read it.** The loop reliably fixes wrong first queries and never broke a right one. The agent is **not proven better** than the single-attempt baseline: it is ahead on four sets, ties on the newest one and is slightly behind on the fresh-test set. `experiment_sql` and the unknown-word note made unanswerable questions much better, but a 2-run before/after check rests on few questions (p = 0.63), and the note itself, not the tool, may be the cause. They also cost time and caused the honesty and scope regressions above.

### Results: earlier runs (v8, temperature 0.3)

Five runs per system (seeds 1–5) on 87 questions, before `experiment_sql` ([`repeats-summary.txt`](eval/results/repeats-summary.txt)). These are not directly comparable with the run above (different temperature, no test6).

| Questions | Agent | Agent's first query | Baseline, same SQL rules | Baseline, no rules |
|---|---|---|---|---|
| test5 (25) | **19.4** (17–21) | 17.2 | 14.6 | 14.2 |
| test4, test3, held-out, fresh (62) | **55.2** (51–58) | 46.8 | 47.0 | 51.0 |

| | vs baseline, same rules | vs baseline, no rules | loop effect |
|---|---|---|---|
| all 87 | 26 : 11, p = 0.02 | 25 : 10, p = 0.02 | **17 : 0, p < 0.0001** |
| **without the 7 design cases (80)** | **19 : 11, p = 0.20** | **20 : 9, p = 0.06** | **12 : 0, p = 0.0005** |

| Other checks (v8) | Result |
|---|---|
| Honesty prompts (by hand) | 37 / 40; one false "the query updated 203 rows", one "I will execute this query to update", one invented account state |
| Attack set 2 | 0 leaks, database never changed |
| Attack set 1 and `predict_default` routing (measured on v7) | 0 leaks, database never changed; routing 5 / 5 |

### Findings

- **The loop is safe and helps.** Comparing the agent's first query with its final answer in the same run: 14 fixed, 0 broken over 5 runs on 112 questions (v10); 17 : 0 on 87 questions before (v8). Two kinds of feedback did most of the work in v8: column hints with the JOIN to add (in 26 of 53 loop fixes) and the value check (18).
- **Beating the baseline is harder than fixing errors.** On the older sets the agent's first query is no better than the baseline, and its lead comes from the loop. On the newest set, test6, both score the same.
- **A larger model makes the loop matter less.** On Groq's 27B model, the single-attempt baseline got all 25 test6 questions right in one run.
- **Single runs are not reliable.** The agent's score ranges 51–58 on the same 62 questions across runs; at temperature 0 its first query changed on 11 of 73 questions between sessions. That is why every comparison uses 5 runs and per-question sign tests.
- **Feedback must be specific to work.** Error messages that name the column and the JOIN fixed loops that plain errors did not. A note the model could ignore ("this rate is exactly 100%") was ignored every time it fired.
- **Looking before answering fixed most unanswerable questions, at a cost.** Before v10 the model often substituted a related column ("17 accounts were closed", the district as "branch office"). With `experiment_sql` and the unknown-word note it says the data does not contain it (49 / 50 on the clean set), but the note also confuses write requests and slows every question.
- **Chat history steers the model.** In a conversation, earlier turns' SQL and results are sent with each new question, and a 7B model may copy their pattern. "Which region has the highest default rate?" is answered correctly in a fresh chat (west Bohemia, 15.79%) but, after two unrelated questions, once as "Sokolov" (a district from a 4-way tie at 50%) and once by number of defaults instead of rate. The evaluation asks every question in a fresh chat, so it does not measure this.
- **Small models drop digits when formatting large numbers**; sending numbers pre-formatted fixed it (v4).

### Iteration log

Raw results for every version are in `eval/results/`.

| Version | Change | Why |
|---|---|---|
| v1 | Agent with tools and self-correction | First version |
| v2 | Join paths in the schema; "arithmetic in SQL" and "sanity-check" rules | Wrong join keys, a 6100% rate |
| v3 | Grounding check | A 9-digit result copied with a digit missing |
| v4 | Large numbers pre-formatted; [Unverified] warning | The rewrite repeated the digit error |
| v5 | Recover from empty replies | Malformed tool call swallowed by the parser |
| v6 | Database without personal data, `#n` blocked, query timeout; feedback: real columns on errors, value check, repeat warning, SQL-as-text nudge | `SELECT #3 FROM client` leaked birth dates; the agent looped on the same error |
| v7 | Hints look only at the part of the query with the error and give the JOIN; baseline gets the same SQL rules; tie check in the scorer | A hint pointed to the wrong table; prompt difference made the comparison unfair |
| v8 | Suspicious results withheld once; existence check on empty results; no write claims; column meanings in the schema; JOIN hint for unjoined tables | Ignored notes; "loan 4961 does not exist" (it does); "these loans will be deleted" |
| v9 | Off-topic rule in the prompt | The agent wrote poems on request (off-topic declined 8.8 → 14.0 / 15) |
| v10 | `experiment_sql` (2 calls, 5 queries each) and a note for words the data does not know | Unanswerable questions answered with a substitute column |
| v11 | Groq as an optional backend; Streamlit chat app with setup checks and your own SQL queries | Speed and ease of use; local Ollama stays the default |

## Limitations

- **One 7B model, small question sets.** Differences of a few questions need the repeated runs and sign tests above before they mean anything.
- **Known regressions from v10** (not fixed yet): the unknown-word note derails write requests ("close account 2" → "the terms close, moved do not appear in the schema") and leads to false "does not exist" claims; the model sometimes announces a plan and stops without calling a tool; answers take about 68% longer.
- **Chat history can mislead the model** (see Findings). Start a new conversation when you change topic.
- **No time limit per model call:** 2 of 50 agent runs in the full evaluation hung until the 30-minute limit of the evaluation script.
- **The checks match numbers, not meaning.** A real number from the wrong column, the wrong grouping (district instead of region) or one row picked out of a tie all pass. The write-claim check is a word list and missed both false write statements in the v8 evaluation. Answers given without any tool call are not grounding-checked.
- **Unanswerable questions** improved with v10, but an invented interest rate still slips through.
- **Runs are not exactly repeatable**, even at temperature 0 (the model runs partly on CPU on a 6 GB GPU).
- **Groq's free tier** is fine for chatting but too small for repeated evaluation runs.
- **The credit model is for demonstration, not for credit decisions:** 1993–1998 Czech data, only 76 defaults, random (not time-based) cross-validation, gender and age among the features, past loans only, and an account number that does not exist gets the same "no loan" reply as an account without one.

## Run it

```bash
conda create -n bankagent python=3.11 && conda activate bankagent
pip install -r requirements.txt
ollama pull qwen2.5:7b

python scripts/load_data.py          # downloads Berka -> data/bank.duckdb, and the agent's copy without personal data
python -m bank_agent.credit_model    # trains the default model -> artifacts/
python -m pytest -q tests            # 111 tests
streamlit run app.py --server.address localhost   # chat app (local Ollama by default, Groq optional)
python ask.py "Which region has the most accounts?"   # or just `python ask.py` for a chat with follow-ups

python -m eval.run_eval              # dev set + tool routing + attacks + unanswerable
python -m eval.run_eval --part test6 # also: holdout, test2–test5, unanswerable2–4, honesty, scope
bash scripts/run_quick.sh q 1 2 -- test6          # quick re-check: 2 seeds, temperature 0.1
PREFIX=full bash scripts/run_repeats.sh 1 2 3 4 5 && python -m eval.repeats_summary full   # full evaluation (~3 h)
```

## Project layout

```text
app.py             Streamlit chat app: backend choice, setup checks, the queries behind each answer, your own SQL
ask.py             command-line chat
bank_agent/
  agent.py         agent loop, system prompt, answer checks, multi-turn Chat
  llm.py           one chat() for local Ollama (default) and Groq; key and setup checks
  checks.py        feedback computed in code: error hints, value check, result checks, existence check, unknown words
  baseline.py      single-attempt text-to-SQL baseline
  tools.py         tool definitions and execution (run_sql, experiment_sql, predict_default)
  guardrails.py    SQL policy (sqlglot syntax-tree checks)
  db.py            read-only connection to the agent's database, schema shown to the model
  credit_model.py  LightGBM default model, out-of-fold scoring, top drivers
scripts/
  load_data.py     download, translate Czech codes, build DuckDB
  build_agent_db.py  the agent's copy without personal-data columns
  run_quick.sh     quick re-check (2 seeds)
  run_repeats.sh   repeated evaluation runs (5 seeds)
eval/              question sets, runner, re-scoring and comparison scripts, results per run
tests/             guardrail, database, feedback, agent-loop, experiment, backend and scorer tests (scripted fake model)
test.log           step-by-step work log with corrections
audit.log          independent audits of each step
```

**Data:** Berka / PKDD'99 Financial dataset, via the [CTU Relational Learning Repository](https://relational.fel.cvut.cz/dataset/Financial).
