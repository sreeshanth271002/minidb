"""
A natural-language REPL for minidb, on top of agent.py.

    python agent_cli.py mydata.db

Requires: pip install anthropic
And an ANTHROPIC_API_KEY set in your environment.
"""

import sys
from minidb import Database
from agent import AgentSession


def repl(db_filename):
    db = Database(db_filename)
    session = AgentSession(db)
    print(f"minidb agent -- connected to {db_filename}")
    print("Ask in plain English. Ctrl-D to quit.\n")
    try:
        while True:
            try:
                msg = input("you> ")
            except EOFError:
                break
            if not msg.strip():
                continue
            try:
                reply = session.ask(msg)
            except Exception as e:
                reply = f"(agent error: {e})"
            print(f"\nagent> {reply}\n")
    finally:
        db.close()
        print("\nGoodbye.")


if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else "agentdb.db"
    repl(filename)