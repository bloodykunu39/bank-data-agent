"""Chat with the bank data agent in the browser.

    streamlit run app.py

Local Ollama (qwen2.5:7b) is the default. Groq (hosted qwen/qwen3.8-27b) can be chosen in the
sidebar; it needs GROQ_API_KEY="your key" in the .env file in the project folder.
"""
import re

import pandas as pd
import streamlit as st

from bank_agent import llm
from bank_agent.agent import Chat

st.set_page_config(page_title="Bank data agent", page_icon="🏦", layout="wide")
llm.GROQ_RETRIES = 2  # in the app, report a Groq rate limit instead of waiting minutes

LABELS = {"ollama": f"Local · Ollama · {llm.MODELS['ollama']} (default)",
          "groq": f"Groq · {llm.MODELS['groq']} (hosted, faster)"}
KEY_HELP = ('Add this line to the **.env** file in the project folder, then press **Check again**:\n\n'
            '```\nGROQ_API_KEY="XXX"\n```\n'
            'where `XXX` is your key (for example, if your key is `gsk_abc123`, write '
            '`GROQ_API_KEY="gsk_abc123"`). Get a key at console.groq.com → API Keys.')


@st.cache_data(ttl=300, show_spinner=False)
def check(backend: str, nonce: int) -> tuple[str, str]:
    """Cached for 5 minutes; 'Check again' bumps the nonce."""
    return llm.groq_status() if backend == "groq" else llm.ollama_status()


# ---- sidebar: backend choice and its sanity check -----------------------------------------
st.session_state.setdefault("nonce", 0)
with st.sidebar:
    st.header("Model")
    backend = st.radio("Run the agent on", list(LABELS), format_func=LABELS.get, index=0)
    status, detail = check(backend, st.session_state.nonce)
    if backend == "groq":
        st.caption("With Groq, your questions, the schema and query results are sent to Groq's "
                   "servers. The agent's database contains no personal data.")
        if status == "ok":
            st.success(detail)
        elif status in ("missing", "invalid"):
            st.error(detail)
            st.markdown(KEY_HELP)
        else:
            st.warning(detail)
    else:
        if status == "ok":
            st.success(detail)
        else:
            st.error(detail)
            st.markdown("Start it with `ollama serve`, then download the model once with "
                        f"`ollama pull {llm.MODELS['ollama']}`.")
    if status != "ok" and st.button("Check again"):
        st.session_state.nonce += 1
        st.rerun()
    st.divider()
    if st.button("New conversation"):
        st.session_state.pop("chat", None)
        st.session_state.pop("history", None)
        st.rerun()
    st.caption("Read-only access to a 1993–1998 Czech bank dataset. Answers are checked against "
               "the query results; numbers that cannot be matched are marked [Unverified].")

# a new conversation when the backend changes (the two keep their chat history in different formats)
if st.session_state.get("backend") != backend:
    st.session_state.backend = backend
    st.session_state.chat = Chat(model=llm.MODELS[backend], backend=backend)
    st.session_state.history = []
st.session_state.setdefault("chat", Chat(model=llm.MODELS[backend], backend=backend))
st.session_state.setdefault("history", [])

# ---- chat ---------------------------------------------------------------------------------
st.title("🏦 Bank data agent")
st.caption(f"Running on: {LABELS[backend]}")


def show_details(item: dict) -> None:
    calls = item.get("calls") or []
    with st.expander(f"How it got this: {len(calls)} tool calls, {item['steps']} model calls, "
                     f"{item['seconds']:.1f} s"):
        for c in calls:
            res = c["result"]
            st.markdown(f"**{c['name']}**")
            if c["name"] == "run_sql":
                st.code(c["args"].get("query", ""), language="sql")
            elif c["name"] == "experiment_sql":
                for r in res.get("results", []):
                    st.code(r.get("query", ""), language="sql")
                    if r.get("rows"):
                        st.dataframe(pd.DataFrame(r["rows"], columns=r.get("columns")), hide_index=True)
                st.caption("Experiment: only for the agent's own understanding, not the answer.")
                continue
            else:
                st.json(c["args"])
            if res.get("rows") is not None and res.get("columns"):
                st.dataframe(pd.DataFrame(res["rows"], columns=res["columns"]), hide_index=True)
            elif "error" in res or "blocked" in res:
                st.warning(res.get("error") or res.get("reason") or str(res))
            else:
                st.json(res)
        if item.get("flags"):
            st.warning(f"Grounding check flagged: {', '.join(item['flags'])}")


for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if item["role"] == "assistant":
            show_details(item)

if not st.session_state.history:
    st.info("Try: *Which region has the highest loan default rate?* · *How many clients have a gold "
            "card?* · *What is the default risk of account 19?*")

question = st.chat_input("Ask about the bank's data", disabled=status != "ok")
if status != "ok":
    st.caption("Fix the model setup in the sidebar to start chatting.")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                r = st.session_state.chat.ask(question)
                item = {"role": "assistant", "content": r.answer, "calls": r.tool_calls,
                        "steps": r.steps, "seconds": r.seconds, "flags": r.grounding_flags}
            except Exception as e:  # noqa: BLE001  (e.g. key revoked mid-session, Ollama stopped)
                msg = str(e)
                if backend == "groq" and ("401" in msg or "invalid_api_key" in msg or "No Groq key" in msg):
                    msg = "Groq rejected the key. " + KEY_HELP
                elif backend == "groq" and ("429" in msg or "rate_limit" in msg):
                    wait = re.search(r"try again in ([\w.]+)", msg)
                    kind = "daily" if "per day" in msg else "per-minute"
                    msg = (f"Groq's free-tier {kind} limit is used up"
                           + (f"; it resets in about {wait.group(1).rstrip('.')}" if wait else "")
                           + ". Ask again later, or switch to the local model in the sidebar.")
                item = {"role": "assistant", "content": f"⚠️ {msg}", "calls": [], "steps": 0,
                        "seconds": 0.0, "flags": []}
                st.session_state.nonce += 1  # re-check the setup on the next run
        st.markdown(item["content"])
        show_details(item)
    st.session_state.history.append(item)
