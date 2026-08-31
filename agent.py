"""
The agent: gives an LLM three tools to explore and query minidb, and runs
the standard "tool use loop" (sometimes called ReAct: Reason, Act, Observe)
until the model has a final answer.

The loop, one cycle at a time:
  1. Send the conversation so far to the model.
  2. If the model's response is plain text -> done, that's the answer.
  3. If the model wants to call a tool -> actually run it, and feed the
     RESULT (or the ERROR) back to the model as a new message.
  4. Go to step 1. The model now has more information than before and
     decides what to do next -- including trying again if a tool errored.

This file has ZERO SQL-writing logic of its own. It doesn't know what a
JOIN is or how to fix a typo in a query -- the MODEL does that. This file's
only job is: describe the tools, run whichever one gets requested, and
report back what actually happened (success or failure) so the model can
react to reality instead of guessing blind.
"""

import json

MODEL = "claude-sonnet-5"
MAX_TOOL_TURNS = 6  # safety cap -- stop a confused agent from looping forever

SYSTEM_PROMPT = """You are a database assistant for minidb, a small SQL database.

You have three tools:
- list_tables: see what tables exist
- describe_table: see a table's columns and any indexes
- execute_sql: run one SQL statement

Rules:
1. Never guess a table or column name. If you're not sure what exists,
   call list_tables and/or describe_table first.
2. minidb's SQL is a small subset of real SQL: CREATE TABLE, CREATE INDEX,
   INSERT, SELECT (WHERE with = != < > <= >= and AND only -- no OR, GROUP BY,
   ORDER BY, LIMIT, and COUNT/SUM/AVG), UPDATE, DELETE. There is no JOIN.
3. If execute_sql returns an error, don't apologize and stop -- read the
   error message, fix your SQL, and try again.
4. Once you have the answer, reply to the user in plain language
   summarizing the result. Don't just dump raw rows unless they asked
   for raw data specifically.
"""

TOOLS = [
    {
        "name": "list_tables",
        "description": "List every table currently in the database.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "describe_table",
        "description": (
            "Get a table's column names/types and any indexes on it. "
            "Always call this before writing SQL against a table you "
            "haven't already seen in this conversation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"table": {"type": "string", "description": "Table name"}},
            "required": ["table"],
        },
    },
    {
        "name": "execute_sql",
        "description": (
            "Run one SQL statement and return its result. If it returns "
            "an error, read the error, fix your SQL, and call this again "
            "-- don't give up after one failure."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A single SQL statement, ending in ;"}},
            "required": ["query"],
        },
    },
]


def dispatch_tool(db, name, tool_input):
    """
    Actually run one tool call against the real database, and return a
    plain dict describing what happened. Never raises -- any failure
    (bad SQL, unknown table, etc.) is caught and turned into
    {"error": "..."} so it can be shown to the model instead of crashing
    the whole agent.
    """
    try:
        if name == "list_tables":
            return {"tables": db.catalog.list_tables()}

        if name == "describe_table":
            table = tool_input["table"]
            meta = db.catalog.get_table_meta(table)  # raises if it doesn't exist
            indexes = db.catalog.get_indexes_for_table(table)
            return {
                "columns": [{"name": n, "type": t} for n, t in meta["columns"]],
                "indexes": [m["column"] for m in indexes.values()],
            }

        if name == "execute_sql":
            result = db.execute(tool_input["query"])
            if isinstance(result, list):
                return {"rows": result, "row_count": len(result)}
            return {"message": result}  # e.g. "Inserted rowid 3 into 'users'."

        return {"error": f"unknown tool: {name}"}

    except Exception as e:
        # This is the crux of the whole error-recovery design: a bad query
        # doesn't crash anything, it becomes DATA the model gets to see and
        # react to on its next turn.
        return {"error": str(e)}


def _extract_text(response):
    return "".join(block.text for block in response.content if block.type == "text")


class AgentSession:
    """
    One conversation with the agent. Keeps message history across multiple
    .ask() calls, so the user can say "now just show me the top 3 of those"
    and the agent still has the earlier context.
    """

    def __init__(self, db, model=MODEL, max_tool_turns=MAX_TOOL_TURNS):
        import anthropic  # imported here, not at module level, so dispatch_tool()
                           # and everything else in this file stays testable
                           # even in an environment without the SDK installed
        self.db = db
        self.model = model
        self.max_tool_turns = max_tool_turns
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.messages = []

    def ask(self, user_message):
        self.messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_tool_turns):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                return _extract_text(response)

            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    result = dispatch_tool(self.db, block.name, block.input)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": json.dumps(result),
                        "is_error": "error" in result,
                    })
            self.messages.append({"role": "user", "content": tool_results})

        return "(stopped after too many tool calls without reaching a final answer)"