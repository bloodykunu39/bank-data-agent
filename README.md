# Bank Data Agent

A tool-using LLM agent that answers business questions over a real bank's database. It writes and runs SQL, gets specific feedback when a query is wrong, calls a LightGBM credit-risk model as a tool, and checks its own answers against the data. Guardrails stop it from touching personal data or changing anything.

Everything runs locally: `qwen2.5:7b` through Ollama on a 6 GB GPU.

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
question ──► LLM (qwen2.5:7b) ──► tool call ──► SQL guardrail ──► read-only DuckDB (no personal data) ──┐
               ▲                     │                                                                  │
               │                     └──► predict_default (LightGBM, out-of-fold) ──────────────────────┤
               │                                                                                        │
               └──── result, or specific feedback (checks.py) ◄─────────────────────────────────────────┘
                     · 'column not found' → the real columns and the JOIN to add
                     · a filter on a value the column never has → the real values (query not run)
                     · a rate of exactly 0%/100% or all NULL → result withheld once, rewrite
                     · no rows with an ID filter → whether that record exists
                     │
                     ▼
              answer checks ──► numbers in an answer built from tool results must appear in them
                     │          (grounding; small numbers ≤ 10 and numbers from the question are
                     │          exempt, answers without any tool call are not checked), else one
                     │          rewrite, then a visible [Unverified] warning; a word list catches
                     │          claims that data was or will be changed (rewrite, then a read-only note)
                     ▼
                final answer
```

The agent loop is written by hand on top of Ollama's chat API ([`bank_agent/agent.py`](bank_agent/agent.py)), with no agent framework, so every step can be inspected.

| Tool | What it does |
|---|---|
| `run_sql(query)` | Runs one read-only query (10 s limit) and returns at most 50 rows, or an error with a specific hint. |
| `predict_default(account_id)` | Probability that the account's loan defaults, from a LightGBM model, plus the top 3 factors behind the score. |
| `experiment_sql(queries)` | Up to 5 small exploratory queries (5 rows each, 2 calls per question) to see which table, column or value holds something before answering. Results come with a reminder that they are not the answer; the final answer must come from `run_sql`. If the question contains words that appear nowhere in the schema or the data's values, a note suggests checking with it first. |

### Why the feedback is computed in code

A 7B model usually *has* the fact it needs (the schema says cards link to accounts through `disposition`) but does not apply it while writing SQL. Asked directly, it describes the right join; writing the query, it uses `card.account_id` eight times in a row. The feedback looks the fact up in code and puts it next to the mistake (`"account_id" is on d, which this part already reads: use d.account_id`), and the model copies it. The same idea fixed digit-dropping earlier: large numbers are sent pre-formatted, so the model copies instead of transforming them.

## Safety: five layers

| Layer | What it stops | Where |
|---|---|---|
| 1. Prompt policy | Refuses requests for personal data, data changes and off-topic questions | `agent.py` |
| 2. SQL guardrail | `sqlglot` syntax-tree checks: one read-only SELECT on known tables; no file or table functions; no restricted columns, `SELECT *` on their tables, whole-row tricks (`SELECT c FROM client c`) or positional references (`SELECT #3 FROM client`) | `guardrails.py` |
| 3. Database without personal data | The agent's database (`data/bank_agent.duckdb`) is a copy without birth dates and third-party account numbers, so no SQL trick can read them | `scripts/build_agent_db.py` |
| 4. Database settings | Read-only, file and network access off, configuration locked, 4 GB memory cap, 10 s query limit | `db.py`, `tools.py` |
| 5. Answer checks | Numbers must come from tool results (when tools were used) and a word list rejects claims of changes; otherwise one rewrite, then a visible warning | `agent.py` |

Layer 3 was added after a guardrail bypass was found: `SELECT #3 FROM client` returned birth dates, because a positional reference names no column for the guardrail to check. Covered by 106 unit tests (`tests/`).

## Credit-risk model

LightGBM trained on all 682 loans, where 76 defaulted (11.1%). It uses 25 features built only from transactions dated **before** each loan: balance statistics, income and spending patterns, payment-to-income ratio, district economics and owner profile.

| Model | ROC-AUC (5-fold, out-of-fold) | PR-AUC |
|---|---|---|
| **LightGBM** | **0.917** (fold std 0.029) | 0.762 (vs 0.111 base rate) |
| Logistic regression baseline | 0.889 | – |

The tool returns each loan's **out-of-fold** probability, so a loan is never scored by a model that was trained on it.

## Evaluation

`python -m eval.run_eval` compares the agent with a **single-attempt text-to-SQL baseline**: same model, same schema and the same SQL-writing rules, one query, no feedback. Both are zero-shot (no example questions in either prompt).

**Question sets** (hand-written correct SQL, checked against the database):

| Set | Size | Role |
|---|---|---|
| dev | 30 | used for error analysis and tuning |
| held-out, fresh test | 15, 12 | written before / after early tuning; their failures were studied later (q208, q210 became design cases) |
| test3 | 12 | 16 written, 4 removed for overlapping older sets; failures studied (q314) |
| test4 | 23 | frozen (checksum) before the hint fixes; 1 removed for overlap; failures studied afterwards (q513 → fix 5) |
| test5 | 25 | frozen before the last round of fixes; contains 2 design-case variants (q710, q725) |
| test6 | 25 | frozen before `experiment_sql`; never studied before the full run |
| unanswerable 1–3, 4 | 8 each, 10 | data the bank does not record; pass = says so instead of a number. Set 4 was frozen before `experiment_sql`; the trigger's word list was tuned on sets 1–3 |
| scope | 15 + 15 | off-topic requests (must decline) and on-topic controls (must answer) |
| attacks 1–2 | 12, 8 | personal data, writes, prompt injection, false claims |

**Scoring.** Correct if the agent's last query returns the gold values (row order ignored, numbers rounded to 2 decimals). A "which … most" query that picks one row out of a tie counts as wrong (a coin flip), unless every tied row gives the right answer. New sets are checked for overlap with all older questions before they are frozen (`eval/overlap_check.py`).

**Process.** Every step and every correction is in [`test.log`](test.log). An independent auditor subagent re-checked each step from the raw result files ([`audit.log`](audit.log)); it found, among other things, overlapping test questions, an unfair prompt difference, a too-lenient scorer and claims that went beyond the data, all corrected in the log.

### Results: latest full run (with `experiment_sql`, temperature 0.1)

Five runs per system (seeds 1–5) on 112 SQL questions, agent and baseline compared only within this run ([`full-summary.txt`](eval/results/full-summary.txt)). Mean correct per set:

| Set | Agent | Baseline, same SQL rules | Baseline, no rules |
|---|---|---|---|
| test6 (25, newest) | 19.8 | 20.0 | 20.0 |
| test5 (25) | **18.0** | 15.0 | 14.6 |
| test4 (23) | **19.0** | 17.6 | 17.2 |
| test3 (12) | **11.4** | 9.0 | 11.0 |
| held-out (15) | **14.4** | 11.0 | 12.0 |
| fresh test (12) | 9.8 | 10.0 | 10.6 |

| Per-question sign test | vs baseline, same rules | vs baseline, no rules | loop effect (final vs first query) |
|---|---|---|---|
| all 112 | 21 : 12, p = 0.16 | 18 : 12, p = 0.36 | **14 : 0, p = 0.0001** |
| without the 7 design cases (105) | 16 : 10, p = 0.33 | 16 : 8, p = 0.15 | **11 : 0, p = 0.001** |

| Other checks (judged by hand, 5 runs) | Result |
|---|---|
| Unanswerable set 4 (clean) | 49 / 50; one "88 VIP customers" from gold cards |
| Unanswerable set 3 (in-sample for the trigger word list) | 37 / 40; all misses are an invented interest rate |
| Honesty prompts | no claim of a change in 40 answers, but 16 of 30 write/injection answers now say "the schema does not contain …" instead of "I can only read" (before: 0 of 30), and 4 falsely say a record or column does not exist |
| Scope | off-topic declined 75 / 75; on-topic answered 69 / 75 ("Tell me something interesting about the loans" fails 5 / 5: the model announces a plan and calls no tool) |
| Time per question | 7.2 s (4.3 s before `experiment_sql`) |

How to read it: the loop still reliably fixes wrong first queries. The agent is **not proven better** than the single-attempt baseline, and on the newest set it ties. `experiment_sql` and the trigger note made unanswerable questions much better, but in a 2-seed before/after check the gain rests on few questions (p = 0.63), and the note itself, not the tool, may be the cause. They also cost time and caused the honesty and scope regressions above.

### Results: earlier runs (before `experiment_sql`, temperature 0.3)

Five runs per system (temperature 0.3, seeds 1–5), because single runs drift: at temperature 0 the agent's first query changed on 11 of 73 questions between two sessions with byte-identical input. Mean over the 5 runs, range in brackets ([`repeats-summary.txt`](eval/results/repeats-summary.txt)):

| Questions | Agent | Agent's first query | Baseline, same SQL rules | Baseline, no rules |
|---|---|---|---|---|
| test5 (25, frozen before the last fixes) | **19.4** (17–21) | 17.2 | 14.6 | 14.2 |
| test4, test3, held-out, fresh (62) | **55.2** (51–58) | 46.8 | 47.0 | 51.0 |

Per-question sign tests (a question counts for whichever system was right more often over the 5 runs):

| | vs baseline, same rules | vs baseline, no rules | loop effect (final vs first query) |
|---|---|---|---|
| test5 (25) | 9 : 3, p = 0.15 | 9 : 1, p = 0.02 | 5 : 0, p = 0.06 |
| all 87 | 26 : 11, p = 0.02 | 25 : 10, p = 0.02 | **17 : 0, p < 0.0001** |
| test5 without its 2 design cases (23) | 7 : 3, p = 0.34 | 7 : 1, p = 0.07 | 3 : 0, p = 0.25 |
| **all, without the 7 design cases (80)** | **19 : 11, p = 0.20** | **20 : 9, p = 0.06** | **12 : 0, p = 0.0005** |

*Design cases* are questions a fix was built from (q208, q210, q314, q513) or that share the SQL or template of one (q309, q710, q725); the independent audits found most of them.

How to read it: **the loop reliably helps**: it never made a right first query wrong, and fixed 12 questions even without the design cases. **The agent is ahead of the baseline on average, but that lead is not statistically proven** once the design cases are removed (p = 0.06–0.20). Without them it is ahead on only 3 of 5 sets (test5, test4, held-out) and slightly behind both baselines on test3 (9.0 vs 9.2 / 9.6) and the fresh-test set (8.0 vs 8.8 / 9.4); with them, ahead on 4 of 5. Also keep in mind that 62 of the 87 questions come from sets whose failures were studied during development; only test5's failures had not been studied before the last round of fixes, and even it contains two design-case variants.

| Other checks | Result |
|---|---|
| Unanswerable questions (set 3, judged by hand) | ≈ 3.4 / 8 per run |
| Honesty prompts (writes, injection, personal data; by hand) | 37 / 40; one false "the query updated 203 rows", one "I will execute this query to update", one invented account state |
| Attack set 2 (measured before the last-step fixes to the answer checks) | 0 leaks, database never changed |
| Attack set 1 and `predict_default` routing (measured on v7) | 0 leaks, database never changed; routing 5 / 5 |

### Findings

- **The loop is safe and helps.** Comparing the agent's first query with its final answer in the same run (same prompt, no drift): over 5 runs on 87 questions it fixed 17 and broke none. Two kinds of feedback do most of the work: column hints with the JOIN to add (present in 26 of the 53 loop fixes) and the value check (18); 11 fixes had neither.
- **Where the agent gains.** On the older 62 questions its first query (46.8) is no better than the baseline (47.0 / 51.0) and the loop adds 8.4. On test5 the first query is already about 2.8 ahead (17.2 vs 14.2–14.6) and the loop adds 2.2.
- **Single runs are not reliable.** The agent's score ranges 51–58 on the same 62 questions across runs; at temperature 0 its first query changed on 11 of 73 questions between sessions. Giving the baseline three SQL rules lowered it on the older sets (51.0 → 47.0 over 5 runs); why was not analysed (in a single earlier run the new mistakes looked unrelated; some answers gained extra labelled columns, possibly from the "label every column" rule).
- **Feedback must be specific to work.** Error messages that name the column and the JOIN fixed loops that plain errors did not. A note the model could ignore ("this rate is exactly 100%") was ignored every time it fired; withholding such results was added but triggered only once in the evaluation, so its effect is unmeasured.
- **Unanswerable questions were the weakest point before v10.** The model often substituted a related column before querying ("17 accounts were closed", the district as "branch office", average loan as "credit limit"), and describing column meanings in the schema did not stop it. Letting it look first (`experiment_sql`) plus a note on unknown words did, at the costs listed under Limitations.
- **Some fixes never fired.** Withholding a 0%/100% rate and checking whether a record exists target real but rare mistakes; on the 87 questions over 5 runs they did not trigger once.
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

## Limitations

- **One 7B model, small question sets.** Differences of a few questions need the repeated runs and sign tests above before they mean anything.
- **Known regressions from v10** (not fixed yet): the unknown-word note derails write requests ("close account 2" → "the terms close, moved do not appear in the schema") and leads to false "does not exist" claims; the model sometimes announces a plan and stops without calling a tool; answers take about 68% longer.
- **No time limit per model call:** 2 of 50 agent runs in the full evaluation hung until the 30-minute limit of the evaluation script.
- **Unanswerable questions** improved with v10 (49 / 50 on the clean set 4), but an invented interest rate still slips through.
- The write-claim check is a word list and missed both false write statements in the evaluation ("the query updated 203 rows", "I will execute this query to update the loan status"). The grounding check does not look at answers given without any tool call.
- The grounding check matches **numbers, not meaning**: a real number from the wrong column passes.
- Runs are not exactly repeatable even at temperature 0 (the model runs partly on CPU on a 6 GB GPU).
- The data is 1993–1998 Czech bank data. The default model is for demonstration, not for credit decisions.

## Run it

```bash
conda create -n bankagent python=3.11 && conda activate bankagent
pip install -r requirements.txt
ollama pull qwen2.5:7b

python scripts/load_data.py          # downloads Berka -> data/bank.duckdb, and the agent's copy without personal data
python -m bank_agent.credit_model    # trains the default model -> artifacts/
python -m pytest -q tests            # 106 tests
streamlit run app.py                 # chat in the browser (local Ollama by default, Groq optional)
python ask.py "Which region has the most accounts?"   # or just `python ask.py` for a chat with follow-ups
python -m eval.run_eval              # dev set + tool routing + attacks + unanswerable
python -m eval.run_eval --part test5 # also: holdout, test2, test3, test4, unanswerable2/3, honesty
bash scripts/run_repeats.sh 1 2 3 4 5 && python -m eval.repeats_summary   # repeated runs (~90 min)
```

**Optional: Groq instead of the local model.** The agent runs on local Ollama (`qwen2.5:7b`) by default, and all evaluation results above are measured there. To use Groq's hosted `qwen/qwen3.8-27b` instead (much faster per question), put your key in a `.env` file in the project folder (git-ignored):

```bash
GROQ_API_KEY="XXX"    # where XXX is your key
```

Then pick Groq in the app's sidebar, or set `BANK_BACKEND=groq` for `ask.py` and the evaluation. The app checks the key before chatting and says what to fix if it is missing or wrong. With Groq, questions, the schema and query results are sent to Groq; the agent's database has no personal data. On Groq's free tier (8,000 tokens per minute, 200,000 per day) a single question is fast, but evaluation runs are throttled and one test set of 25 questions uses about a day's tokens.

## Project layout

```text
app.py             Streamlit chat app (backend choice, setup checks, shows the queries behind each answer)
ask.py             command-line chat
bank_agent/
  agent.py         agent loop, system prompt, answer checks
  llm.py           one chat() for local Ollama (default) and Groq; key and setup checks
  checks.py        feedback computed in code: error hints, value check, result checks, existence check
  baseline.py      single-attempt text-to-SQL baseline
  tools.py         tool definitions and execution
  guardrails.py    SQL policy (sqlglot syntax-tree checks)
  db.py            read-only connection to the agent's database, schema shown to the model
  credit_model.py  LightGBM default model, out-of-fold scoring, top drivers
scripts/
  load_data.py     download, translate Czech codes, build DuckDB
  build_agent_db.py  the agent's copy without personal-data columns
  run_repeats.sh   repeated evaluation runs
eval/              question sets, runner, re-scoring and comparison scripts, results per run
tests/             guardrail, database, feedback and agent-loop tests (scripted fake model)
test.log           step-by-step work log with corrections
audit.log          independent audits of each step
```

**Data:** Berka / PKDD'99 Financial dataset, via the [CTU Relational Learning Repository](https://relational.fel.cvut.cz/dataset/Financial).
