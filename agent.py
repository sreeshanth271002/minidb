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

You have four tools:
- list_tables: see what tables exist
- describe_table: see a table's columns and any indexes
- execute_sql: run one SQL statement
- import_csv: load a CSV file from disk into a brand new table

Rules:
1. Never guess a table or column name. If you're not sure what exists,
   call list_tables and/or describe_table first.
2. minidb's SQL is a small subset of real SQL: CREATE TABLE, CREATE INDEX,
   INSERT, SELECT (WHERE with = != < > <= >= and AND only -- no OR, GROUP BY,
   ORDER BY, LIMIT, and COUNT/SUM/AVG), UPDATE, DELETE. There is no JOIN.
3. If execute_sql returns an error, don't apologize and stop -- read the
   error message, fix your SQL, and try again.
4. If the user mentions a CSV file, wants to load/import/upload data, or
   wants to "chat with" a data file, use import_csv rather than trying to
   write CREATE TABLE / INSERT statements by hand.
5. Once you have the answer, reply to the user in plain language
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
    {
        "name": "import_csv",
        "description": (
            "Import a CSV file from disk into a brand new table. Column "
            "types (INTEGER, REAL, or TEXT) are inferred automatically "
            "from the data -- you don't need to know or specify the schema "
            "yourself. Fails if a table with that name already exists."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the CSV file on disk"},
                "table_name": {
                    "type": "string",
                    "description": "Table name to create. If omitted, inferred from the filename.",
                },
            },
            "required": ["path"],
        },
    },
]


def _looks_like_int(v):
    try:
        int(v)
        return True
    except ValueError:
        return False


def _looks_like_float(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def _infer_column_types(rows, headers):
    """For each column, check every non-empty value: all ints -> INTEGER,
    all floats (int check already failed) -> REAL, otherwise -> TEXT."""
    types = {}
    for col in headers:
        values = [row[col] for row in rows if row[col]]
        if not values:
            types[col] = "TEXT"
        elif all(_looks_like_int(v) for v in values):
            types[col] = "INTEGER"
        elif all(_looks_like_float(v) for v in values):
            types[col] = "REAL"
        else:
            types[col] = "TEXT"
    return types


def _sanitize_identifier(name):
    """Turn an arbitrary CSV header/filename into a valid minidb identifier."""
    import re
    name = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not name or name[0].isdigit():
        name = f"col_{name}"
    from sql_engine import KEYWORDS  # avoid colliding with a reserved word like ORDER
    if name.upper() in KEYWORDS:
        name = name + "_"
    return name


def _import_csv(db, path, table_name=None):
    import csv
    import os

    if not os.path.exists(path):
        raise ValueError(f"file not found: {path}")

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        if not headers:
            raise ValueError("CSV has no header row")
        rows = list(reader)
    if not rows:
        raise ValueError("CSV has a header but no data rows")

    if not table_name:
        table_name = _sanitize_identifier(os.path.splitext(os.path.basename(path))[0])

    col_types = _infer_column_types(rows, headers)
    safe_headers = [_sanitize_identifier(h) for h in headers]

    # Build and run the CREATE TABLE through normal SQL -- this part is
    # simple, fixed-shape text (just identifiers and type names), so there's
    # no quoting risk here the way there would be with arbitrary row data.
    columns_sql = ", ".join(f"{sh} {col_types[h]}" for h, sh in zip(headers, safe_headers))
    db.execute(f"CREATE TABLE {table_name} ({columns_sql});")

    # For the actual DATA, skip the SQL text/parser entirely and call
    # Table.insert() directly -- sidesteps quote-escaping arbitrary CSV
    # content (e.g. a name like O'Brien) altogether. minidb has no NULL,
    # so an empty cell becomes 0 (numeric columns) or "" (text columns).
    table = db.get_table(table_name)
    for row in rows:
        values = [
            (row[h] if row[h] else (0 if col_types[h] in ("INTEGER", "REAL") else ""))
            for h in headers
        ]
        table.insert(values)

    return {
        "table": table_name,
        "columns": [{"name": sh, "type": col_types[h]} for h, sh in zip(headers, safe_headers)],
        "rows_imported": len(rows),
    }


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

        if name == "import_csv":
            return _import_csv(db, tool_input["path"], tool_input.get("table_name"))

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