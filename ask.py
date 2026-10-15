"""Ask the agent a question from the command line.

    python ask.py "Which region has the highest loan default rate?"
"""
import sys

from bank_agent.agent import run_agent

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    result = run_agent(question, verbose=True)
    print(f"\n{result.answer}\n\n({result.steps} model calls, {len(result.tool_calls)} tool calls, "
          f"{result.seconds:.1f}s)")
