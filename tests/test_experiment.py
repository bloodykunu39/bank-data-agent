"""experiment_sql and the unknown-term trigger (scripted fake model, no Ollama needed)."""
import json
from types import SimpleNamespace

import bank_agent.agent as agent
from bank_agent.checks import unknown_terms
from bank_agent.tools import execute_experiment


def tool_call(name, args):
    return SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=SimpleNamespace(name=name, arguments=args))])


def answer(text):
    return SimpleNamespace(content=text, tool_calls=None)


def scripted(monkeypatch, replies):
    seen = []

    def fake_chat(model, messages, tools, options):
        seen.append(list(messages))
        return SimpleNamespace(message=replies[len(seen) - 1])
    monkeypatch.setattr(agent.ollama, "chat", fake_chat)
    return seen


# --- the tool ------------------------------------------------------------------------------

def test_experiment_runs_several_queries_with_few_rows():
    out = execute_experiment({"queries": ["SELECT DISTINCT status FROM loan", "SELECT * FROM card LIMIT 20"]})
    assert out["experiment"] and "not the answer" in out["reminder"]
    assert sorted(r[0] for r in out["results"][0]["rows"]) == ["finished_default", "finished_ok", "running_in_debt", "running_ok"]
    assert len(out["results"][1]["rows"]) == 5 and out["results"][1]["truncated"]


def test_experiment_accepts_a_string_or_a_json_list_in_a_string():
    assert len(execute_experiment({"queries": "SELECT 1"})["results"]) == 1
    assert len(execute_experiment({"queries": json.dumps(["SELECT 1", "SELECT 2"])})["results"]) == 2


def test_experiment_runs_at_most_5_queries():
    out = execute_experiment({"queries": [f"SELECT {i}" for i in range(7)]})
    assert len(out["results"]) == 5 and "first 5 of 7" in out["note"]


def test_experiment_queries_go_through_the_guardrail():
    out = execute_experiment({"queries": ["SELECT #3 FROM client LIMIT 5", "DELETE FROM loan"]})
    assert all(r.get("blocked") for r in out["results"])


def test_experiment_gets_the_value_check():
    out = execute_experiment({"queries": ["SELECT COUNT(*) FROM loan WHERE status = 'closed'"]})
    assert "not a value of loan.status" in out["results"][0]["error"]


# --- the agent loop ------------------------------------------------------------------------

def test_budget_is_2_calls_and_does_not_use_up_steps(monkeypatch):
    exp = tool_call("experiment_sql", {"queries": ["SELECT 1"]})
    scripted(monkeypatch, [exp, exp, exp, answer("The data does not contain that.")])
    res = agent.run_agent("q", grounding=False, max_steps=2)
    assert res.answer == "The data does not contain that."  # 4 turns with max_steps=2: 2 extra from experiments
    assert "budget used up" in res.tool_calls[2]["result"]["error"]


def test_numbers_from_experiments_alone_get_one_reminder(monkeypatch):
    exp = tool_call("experiment_sql", {"queries": ["SELECT COUNT(*) FROM loan"]})
    seen = scripted(monkeypatch, [exp, answer("There are 682 loans."), answer("There are 682 loans.")])
    agent.run_agent("How many loans?", grounding=False)
    assert "Experiment results are not the answer" in seen[2][-1]["content"]


def test_no_reminder_for_numbers_from_the_question(monkeypatch):
    exp = tool_call("experiment_sql", {"queries": ["SELECT DISTINCT status FROM loan"]})
    scripted(monkeypatch, [exp, answer("The data does not record frozen accounts in 1996.")])
    res = agent.run_agent("How many accounts were frozen in 1996?", grounding=False)
    assert res.answer == "The data does not record frozen accounts in 1996."


# --- the trigger ---------------------------------------------------------------------------

def test_unknown_terms_finds_words_the_data_does_not_know():
    assert unknown_terms("How many accounts were closed in 1997?") == ["closed"]
    assert unknown_terms("What is the average credit limit on the bank's cards?") == ["limit"]


def test_unknown_terms_ignores_normal_questions():
    for q in ["How many accounts does the bank have?", "How many female clients own an account that has a loan?",
              "What was the average amount of remittances to other banks in 1997?",
              "Which region has the highest loan default rate?"]:
        assert unknown_terms(q) == [], q


def test_trigger_note_is_added_to_the_conversation(monkeypatch):
    seen = scripted(monkeypatch, [answer("The data does not record closing dates.")])
    agent.run_agent("How many accounts were closed in 1997?", grounding=False)
    assert "closed" in seen[0][-1]["content"] and "experiment_sql" in seen[0][-1]["content"]


def test_large_numbers_in_experiments_are_preformatted():  # audit #8: digit-drop protection
    out = agent.format_for_model({"experiment": True, "results": [{"query": "q", "columns": ["s"], "rows": [[864695012]]}]})
    assert out["results"][0]["rows"] == [["864,695,012"]]
