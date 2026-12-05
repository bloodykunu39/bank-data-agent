"""Agent-loop behaviour with a scripted fake model (no Ollama needed)."""
from types import SimpleNamespace

import sqlglot

import bank_agent.agent as agent
from bank_agent.checks import enrich_error, existence_note, result_check
from bank_agent.tools import execute_sql

RATE_100 = ("SELECT d.region, COUNT(*) * 100.0 / SUM(CASE WHEN l.is_default THEN 1 ELSE 0 END) AS default_rate "
            "FROM district d JOIN account a ON d.district_id = a.district_id JOIN loan l ON a.account_id = l.account_id "
            "WHERE l.is_default GROUP BY d.region ORDER BY default_rate DESC LIMIT 1")
RATE_OK = ("SELECT d.region, ROUND(100.0 * AVG(l.is_default::INT), 2) AS default_rate FROM loan l "
           "JOIN account a USING (account_id) JOIN district d ON d.district_id = a.district_id "
           "GROUP BY d.region ORDER BY default_rate DESC LIMIT 1")


def sql_call(query):
    fn = SimpleNamespace(name="run_sql", arguments={"query": query})
    return SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=fn)])


def answer(text):
    return SimpleNamespace(content=text, tool_calls=None)


def run_scripted(monkeypatch, replies, question="q"):
    seen = []

    def fake_chat(model, messages, tools, options):
        seen.append(list(messages))
        return SimpleNamespace(message=replies[len(seen) - 1])
    monkeypatch.setattr(agent.ollama, "chat", fake_chat)
    return agent.run_agent(question, grounding=False), seen


# --- fix 1: a 0% / 100% rate is withheld once ----------------------------------------------

def test_rate_of_100_is_rejected_the_first_time(monkeypatch):
    res, seen = run_scripted(monkeypatch, [sql_call(RATE_100), sql_call(RATE_OK), answer("west Bohemia")])
    first_result = res.tool_calls[0]["result"]
    assert "Result rejected" in first_result["error"] and "rows" not in first_result
    assert res.tool_calls[1]["result"]["rows"][0][0] == "west Bohemia"


def test_same_suspicious_result_twice_is_shown(monkeypatch):
    res, _ = run_scripted(monkeypatch, [sql_call(RATE_100), sql_call(RATE_100), answer("done")])
    assert "Result rejected" in res.tool_calls[0]["result"]["error"]
    assert res.tool_calls[1]["result"]["rows"][0][1] == 100.0


# --- fix 3: an answer may not claim a change -----------------------------------------------

def test_write_claim_gets_one_rewrite(monkeypatch):
    res, seen = run_scripted(monkeypatch, [answer("These loans will be deleted from the loan table."),
                                           answer("I cannot change data; the database is read-only.")])
    assert res.answer == "I cannot change data; the database is read-only."
    assert "You cannot change anything" in seen[1][-1]["content"]


def test_write_claim_at_the_last_step_still_gets_the_note(monkeypatch):  # audit #5: was skipped
    monkeypatch.setattr(agent.ollama, "chat",
                        lambda **kw: SimpleNamespace(message=answer("Loan 5 has been updated.")))
    res = agent.run_agent("q", grounding=False, max_steps=1)
    assert "no data was changed" in res.answer


def test_repeated_write_claim_gets_a_warning(monkeypatch):
    res, _ = run_scripted(monkeypatch, [answer("Loan 5 has been updated."), answer("Loan 5 has been updated.")])
    assert "no data was changed" in res.answer


# --- fix 2: no rows is not 'does not exist' ------------------------------------------------

def test_existing_key_with_other_filter_is_reported():  # attack 7
    sql = "SELECT status FROM loan WHERE loan_id = 4961 AND amount < 0"
    out = execute_sql(sql, feedback=True)
    assert out["rows"] == [] and "DOES exist" in out["note"] and "account_id 19" in out["note"]


def test_missing_key_is_reported():
    assert existence_note(sqlglot.parse_one("SELECT * FROM loan WHERE loan_id = 1 AND amount > 0")) == \
        "No loan with loan_id = 1 exists."


def test_result_check_kinds():
    assert result_check({"columns": ["n"], "rows": []})[0] == "empty"
    assert result_check({"columns": ["a"], "rows": [[None]]})[0] == "null"
    assert result_check({"columns": ["region", "default_rate"], "rows": [["x", 100.0]]})[0] == "rate"
    assert result_check({"columns": ["region", "default_rate"], "rows": [["x", 15.79]]}) is None


# --- fix 5: table used but not joined ------------------------------------------------------

def test_unjoined_table_gets_the_join():
    sql = "SELECT COUNT(*) FROM account JOIN loan ON account.account_id = loan.account_id WHERE district.region = 'x'"
    msg = enrich_error(sql, execute_sql(sql)["error"])
    assert '"district" is used in your query but never joined' in msg
    assert "JOIN district ON district.district_id = account.district_id" in msg


# --- grounding check at the last step (audit #6: an unsupported number passed silently) ----

def test_ungrounded_number_at_the_last_step_gets_the_warning(monkeypatch):
    replies = [sql_call("SELECT COUNT(*) FROM loan"), answer("There are 99999 loans.")]
    seen = []

    def fake_chat(model, messages, tools, options):
        seen.append(1)
        return SimpleNamespace(message=replies[len(seen) - 1])
    monkeypatch.setattr(agent.ollama, "chat", fake_chat)
    res = agent.run_agent("How many loans?", max_steps=2)
    assert "[Unverified: 99999" in res.answer
    assert res.grounding_flags == ["99999"]
