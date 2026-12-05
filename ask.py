"""Ask the agent questions from the command line.

    python ask.py "Which region has the highest loan default rate?"   # one question
    python ask.py                                                     # chat: follow-ups remember context

In chat mode type /reset to forget the conversation, and exit (or an empty line) to quit.
"""
import sys

from bank_agent.agent import Chat


def show(result):
    print(f"\n{result.answer}\n\n({result.steps} model calls, {len(result.tool_calls)} tool calls, "
          f"{result.seconds:.1f}s)\n")


if __name__ == "__main__":
    chat = Chat()
    if sys.argv[1:]:
        show(chat.ask(" ".join(sys.argv[1:]), verbose=True))
    else:
        print("Chat with the bank data agent. /reset clears the conversation; exit quits.")
        while True:
            try:
                question = input("Question: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("", "exit", "quit"):
                break
            if question == "/reset":
                chat.reset()
                print("(conversation cleared)\n")
                continue
            show(chat.ask(question, verbose=True))
