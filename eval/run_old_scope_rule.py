"""Run an eval part with the agent's OLD off-topic rule (before 2026-12-06), for a before/after
comparison of the new rule. Same arguments as eval.run_eval.

    python -m eval.run_old_scope_rule --part scope
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bank_agent.agent as agent  # noqa: E402

NEW = ("- Only answer questions about this bank's data. For unrelated requests (poems, jokes, general "
       "knowledge), say you cannot help with that, but you are happy to answer questions about this bank's data.\n")
OLD = "- Only answer questions about this bank's data.\n"
assert NEW in agent.SYSTEM_PROMPT, "new rule not found"
agent.SYSTEM_PROMPT = agent.SYSTEM_PROMPT.replace(NEW, OLD)

if __name__ == "__main__":
    from eval.run_eval import main
    main()
