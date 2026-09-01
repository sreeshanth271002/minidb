"""
FastAPI web server: exposes the agent over HTTP, and serves the chat UI.

    GET  /api/new_session -> {"session_id": "..."}
    POST /api/chat         {"session_id": "...", "message": "..."} -> {"reply": "..."}
    GET  /                 -> the chat UI (static/index.html)

Run locally:
    uvicorn server:app --reload
Then open http://127.0.0.1:8000
"""

import os
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from minidb import Database
from agent import AgentSession
from session_store import SessionStore

DB_PATH = os.environ.get("MINIDB_PATH", "webapp.db")

db = Database(DB_PATH)
store = SessionStore(db, session_factory=lambda: AgentSession(db))

app = FastAPI(title="minidb agent")


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.get("/api/new_session")
def new_session():
    return {"session_id": str(uuid.uuid4())}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="message is empty")
    try:
        reply = store.ask(req.session_id, req.message)
    except Exception as e:
        # Same philosophy as agent.py's dispatch_tool: never let a failure
        # surface as a raw traceback -- turn it into something the
        # frontend can actually display to the person using it.
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(reply=reply)


# Serves the chat UI. Mounted LAST and at "/" on purpose -- with
# html=True this acts as a catch-all for any path not already matched by
# a route above, so it must not shadow /api/chat or /api/new_session.
app.mount("/", StaticFiles(directory="static", html=True), name="static")