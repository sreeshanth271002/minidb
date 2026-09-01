"""
SessionStore: keeps one AgentSession per chat session_id, so multiple
browser tabs (or multiple people) can each have their own ongoing
conversation while all sharing the same underlying database.

Deliberately has ZERO FastAPI import. server.py is the only file that
touches the web framework -- this file is plain Python, so it's testable
(see test_session_store.py) even somewhere FastAPI isn't installed, and
it doesn't need to know anything about HTTP.
"""


class SessionStore:
    def __init__(self, db, session_factory):
        """
        db: a minidb Database instance, shared by every session.
        session_factory: a zero-argument callable that returns a new
            AgentSession-like object. Passed in rather than imported and
            constructed directly here (dependency injection) -- that's
            what lets tests substitute a fake session with no API key,
            no network call, and no cost.
        """
        self.db = db
        self._session_factory = session_factory
        self.sessions = {}

    def get_or_create(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = self._session_factory()
        return self.sessions[session_id]

    def ask(self, session_id, message):
        session = self.get_or_create(session_id)
        return session.ask(message)

    def session_count(self):
        return len(self.sessions)