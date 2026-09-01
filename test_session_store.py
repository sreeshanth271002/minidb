"""
Tests SessionStore's routing/reuse logic with a FAKE agent session --
no Anthropic API call, no network, no FastAPI needed, no cost.
"""

from minidb import Database
from session_store import SessionStore


class FakeAgentSession:
    """Stands in for the real AgentSession. Just proves SessionStore
    creates one session per session_id and reuses it correctly."""
    _next_id = 0

    def __init__(self):
        FakeAgentSession._next_id += 1
        self.id = FakeAgentSession._next_id

    def ask(self, message):
        return f"[fake session {self.id}] you said: {message}"


db = Database("session_store_test.db")
store = SessionStore(db, session_factory=FakeAgentSession)

print("--- same session_id reuses the same AgentSession ---")
r1 = store.ask("alice", "hello")
r2 = store.ask("alice", "again")
print(r1)
print(r2)
assert "[fake session 1]" in r1 and "[fake session 1]" in r2, "expected the SAME session reused"

print("\n--- a different session_id gets its OWN AgentSession ---")
r3 = store.ask("bob", "hi")
print(r3)
assert "[fake session 2]" in r3, "expected a NEW session for a different id"

print(f"\nsession_count() = {store.session_count()} (expected 2)")
assert store.session_count() == 2

db.close()
print("\nAll session_store checks passed.")