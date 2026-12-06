"""One chat() for both backends, so the agent loop and the baseline do not care which runs the model.

Local Ollama (qwen2.5:7b) is the default and the backend all evaluation results are measured on.
Groq (hosted) is optional: BANK_BACKEND=groq, or the backend argument (the chat app passes it).
BANK_MODEL overrides the model. The Groq key comes from GROQ_API_KEY, in the environment or in
the project's .env file. Replies always look like Ollama's: .content and
.tool_calls[i].function.name / .arguments (a dict), so the loop code is the same for both.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import ollama

MODELS = {"ollama": "qwen2.5:7b", "groq": "qwen/qwen3.8-27b"}
BACKEND = os.environ.get("BANK_BACKEND", "ollama")
MODEL = os.environ.get("BANK_MODEL", MODELS[BACKEND])
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# Retries on 429 wait for the server's retry-after: fine for evaluation scripts, too slow for the chat
# app, which sets this low and tells the user instead.
GROQ_RETRIES = int(os.environ.get("BANK_GROQ_RETRIES", 12))
_client, _client_key = None, None


def groq_key() -> str | None:
    """The key from the environment or .env, re-read each time (it may be added while the app runs)."""
    from dotenv import dotenv_values
    return (dotenv_values(ENV_FILE).get("GROQ_API_KEY") if ENV_FILE.exists() else None) \
        or os.environ.get("GROQ_API_KEY") or None


def groq_status() -> tuple[str, str]:
    """('ok' | 'missing' | 'invalid' | 'unreachable', detail). Never returns the key itself."""
    key = groq_key()
    if not key or not key.strip():
        return "missing", "No GROQ_API_KEY found."
    from groq import APIConnectionError, AuthenticationError, Groq
    try:
        ids = {m.id for m in Groq(api_key=key.strip(), max_retries=1).models.list().data}
    except AuthenticationError:
        return "invalid", "Groq rejected the key (wrong or revoked)."
    except APIConnectionError:
        return "unreachable", "Could not reach Groq (no internet connection?)."
    except Exception as e:  # noqa: BLE001  (rate limit, server error: report, do not crash the app)
        return "unreachable", f"Groq check failed: {type(e).__name__}."
    if MODELS["groq"] not in ids:
        return "unreachable", f"The key works, but Groq does not offer {MODELS['groq']} to it."
    return "ok", "Key accepted."


def ollama_status() -> tuple[str, str]:
    """('ok' | 'no_model' | 'unreachable', detail)."""
    try:
        names = {m.model for m in ollama.list().models}
    except Exception:  # noqa: BLE001
        return "unreachable", "Ollama is not running."
    if not any(n == MODELS["ollama"] or n.startswith(MODELS["ollama"] + ":") for n in names):
        return "no_model", f"Ollama is running but {MODELS['ollama']} is not downloaded."
    return "ok", "Ollama is running."


def _groq():
    global _client, _client_key
    key = groq_key()
    if not key:
        raise RuntimeError('No Groq key: add GROQ_API_KEY="your key" to the .env file in the project folder.')
    if _client is None or (key, GROQ_RETRIES) != _client_key:  # rebuild when the key or retries change
        from groq import Groq
        _client, _client_key = Groq(api_key=key.strip(), max_retries=GROQ_RETRIES), (key, GROQ_RETRIES)
    return _client


def _to_openai(messages: list) -> list:
    """Ollama-style history → OpenAI/Groq format: tool calls need ids, tool results refer to them."""
    out, pending = [], []
    for m in messages:
        if not isinstance(m, dict):  # a reply object from an earlier step
            m = {"role": "assistant", "content": m.content or "", "tool_calls": m.tool_calls or []}
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls = [{"id": getattr(tc, "id", None) or f"call_{len(out)}_{i}", "type": "function",
                      "function": {"name": tc.function.name, "arguments": json.dumps(tc.function.arguments or {})}}
                     for i, tc in enumerate(m["tool_calls"])]
            pending = [c["id"] for c in calls]
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"],
                        "tool_call_id": pending.pop(0) if pending else "call_unknown"})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def chat(model: str, messages: list, options: dict, tools: list | None = None, backend: str | None = None):
    """Returns the reply message (Ollama shape)."""
    backend = backend or BACKEND
    kw = {"tools": tools} if tools else {}
    if backend == "ollama":
        return ollama.chat(model=model, messages=messages, options=options, **kw).message
    from groq import BadRequestError
    try:
        r = _groq().chat.completions.create(model=model, messages=_to_openai(messages),
                                            temperature=options.get("temperature", 0),
                                            seed=options.get("seed", 0), **kw)
    except BadRequestError as e:
        if "tool_use_failed" not in str(e):
            raise
        # Groq rejects a malformed tool call server-side; Ollama's parser swallows it into an empty
        # reply. Return the same empty reply, so the loop's existing "your last reply was empty" applies.
        return SimpleNamespace(role="assistant", content="", tool_calls=None)
    m = r.choices[0].message
    calls = []
    for tc in m.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments or "{}")
        except ValueError:
            args = {}
        calls.append(SimpleNamespace(id=tc.id, function=SimpleNamespace(name=tc.function.name, arguments=args)))
    return SimpleNamespace(role="assistant", content=m.content or "", tool_calls=calls or None)
