"""Backend switch (bank_agent/llm.py): no network needed."""
from types import SimpleNamespace

import pytest

from bank_agent import llm


def test_history_is_converted_with_matching_tool_call_ids():
    reply = SimpleNamespace(content="", tool_calls=[
        SimpleNamespace(id="abc", function=SimpleNamespace(name="run_sql", arguments={"query": "SELECT 1"}))])
    out = llm._to_openai([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, reply,
                          {"role": "tool", "tool_name": "run_sql", "content": "{\"rows\": [[1]]}"}])
    assert out[2]["tool_calls"][0]["id"] == "abc"
    assert out[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "SELECT 1"}'
    assert out[3] == {"role": "tool", "content": "{\"rows\": [[1]]}", "tool_call_id": "abc"}


def test_ollama_replies_without_ids_get_one():
    reply = SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=SimpleNamespace(name="run_sql", arguments={}))])
    out = llm._to_openai([reply, {"role": "tool", "content": "{}"}])
    assert out[1]["tool_call_id"] == out[0]["tool_calls"][0]["id"]


@pytest.mark.parametrize("content", ["OTHER=1\n", 'GROQ_API_KEY=""\n'])
def test_missing_key_is_reported(tmp_path, monkeypatch, content):
    env = tmp_path / ".env"
    env.write_text(content)
    monkeypatch.setattr(llm, "ENV_FILE", env)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm.groq_status()[0] == "missing"
    with pytest.raises(RuntimeError, match='GROQ_API_KEY="your key"'):
        llm._groq()


def test_rejected_tool_call_becomes_an_empty_reply(monkeypatch):
    from groq import BadRequestError
    import httpx

    def fail(**kw):
        raise BadRequestError("tool_use_failed", response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
                              body={"error": {"code": "tool_use_failed"}})
    monkeypatch.setattr(llm, "_groq", lambda: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail))))
    msg = llm.chat("m", [{"role": "user", "content": "q"}], {"temperature": 0}, tools=[{}], backend="groq")
    assert msg.content == "" and msg.tool_calls is None
