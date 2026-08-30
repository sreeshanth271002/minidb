"""
A tiny SQL engine: tokenizer -> parser -> AST -> executor.

Supports:
  CREATE TABLE name (col TYPE, col TYPE, ...)
  INSERT INTO name VALUES (v1, v2, ...)
  SELECT * FROM name [WHERE col OP val [AND col OP val ...]]
  DELETE FROM name [WHERE ...]

OP is one of: = != < > <= >=

This is deliberately small. Real SQL parsers (and query planners) are a
huge amount of engineering -- but the shape here (tokenize -> parse into
an AST -> execute the AST) is the same shape a real one uses.
"""

import re

# ---------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------

TOKEN_SPEC = [
    ("NUMBER",  r"\d+\.\d+|\d+"),
    ("STRING",  r"'[^']*'|\"[^\"]*\""),
    ("ID",      r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP",      r"<=|>=|!=|<>|=|<|>|\*|,|\(|\)|;"),
    ("SKIP",    r"[ \t\n\r]+"),
    ("MISMATCH", r"."),
]
TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC))

KEYWORDS = {
    "CREATE", "TABLE", "INSERT", "INTO", "VALUES", "SELECT", "FROM",
    "WHERE", "AND", "DELETE", "INTEGER", "TEXT", "REAL",
}


def tokenize(sql):
    tokens = []
    for m in TOKEN_RE.finditer(sql):
        kind = m.lastgroup
        text = m.group()
        if kind == "SKIP":
            continue
        if kind == "MISMATCH":
            raise SyntaxError(f"Unexpected character: {text!r}")
        if kind == "ID" and text.upper() in KEYWORDS:
            kind = text.upper()
            text = text.upper()
        tokens.append((kind, text))
    tokens.append(("EOF", None))
    return tokens


# ---------------------------------------------------------------------
# Parser  (hand-written recursive descent -> returns a plain dict AST)
# ---------------------------------------------------------------------

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos]

    def advance(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind):
        tok = self.advance()
        if tok[0] != kind:
            raise SyntaxError(f"expected {kind}, got {tok}")
        return tok

    def parse(self):
        kind = self.peek()[0]
        if kind == "CREATE":
            return self.parse_create()
        if kind == "INSERT":
            return self.parse_insert()
        if kind == "SELECT":
            return self.parse_select()
        if kind == "DELETE":
            return self.parse_delete()
        raise SyntaxError(f"unexpected statement start: {self.peek()}")

    def parse_create(self):
        self.expect("CREATE")
        self.expect("TABLE")
        table = self.expect("ID")[1]
        self.expect("OP")  # (
        columns = []
        while True:
            col_name = self.expect("ID")[1]
            col_type_tok = self.advance()
            if col_type_tok[0] not in ("INTEGER", "TEXT", "REAL"):
                raise SyntaxError(f"unknown column type: {col_type_tok}")
            columns.append((col_name, col_type_tok[0]))
            nxt = self.advance()
            if nxt == ("OP", ")"):
                break
            if nxt != ("OP", ","):
                raise SyntaxError(f"expected ',' or ')', got {nxt}")
        self._skip_semicolon()
        return {"type": "create_table", "table": table, "columns": columns}

    def parse_insert(self):
        self.expect("INSERT")
        self.expect("INTO")
        table = self.expect("ID")[1]
        self.expect("VALUES")
        self.expect("OP")  # (
        values = []
        while True:
            values.append(self._parse_literal())
            nxt = self.advance()
            if nxt == ("OP", ")"):
                break
            if nxt != ("OP", ","):
                raise SyntaxError(f"expected ',' or ')', got {nxt}")
        self._skip_semicolon()
        return {"type": "insert", "table": table, "values": values}

    def parse_select(self):
        self.expect("SELECT")
        self.expect("OP")  # '*' -- we only support SELECT * for simplicity
        self.expect("FROM")
        table = self.expect("ID")[1]
        where = self._maybe_parse_where()
        self._skip_semicolon()
        return {"type": "select", "table": table, "where": where}

    def parse_delete(self):
        self.expect("DELETE")
        self.expect("FROM")
        table = self.expect("ID")[1]
        where = self._maybe_parse_where()
        self._skip_semicolon()
        return {"type": "delete", "table": table, "where": where}

    def _maybe_parse_where(self):
        if self.peek()[0] != "WHERE":
            return None
        self.advance()
        conditions = [self._parse_condition()]
        while self.peek()[0] == "AND":
            self.advance()
            conditions.append(self._parse_condition())
        return conditions  # list of (col, op, value), implicitly AND-ed

    def _parse_condition(self):
        col = self.expect("ID")[1]
        op = self.expect("OP")[1]
        if op not in ("=", "!=", "<>", "<", ">", "<=", ">="):
            raise SyntaxError(f"unsupported operator: {op}")
        value = self._parse_literal()
        return (col, op, value)

    def _parse_literal(self):
        tok = self.advance()
        if tok[0] == "NUMBER":
            return float(tok[1]) if "." in tok[1] else int(tok[1])
        if tok[0] == "STRING":
            return tok[1][1:-1]  # strip quotes
        raise SyntaxError(f"expected a literal value, got {tok}")

    def _skip_semicolon(self):
        if self.peek() == ("OP", ";"):
            self.advance()


def parse_sql(sql):
    return Parser(tokenize(sql)).parse()


# ---------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------

_OPS = {
    "=": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<>": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    ">": lambda a, b: a > b,
    "<=": lambda a, b: a <= b,
    ">=": lambda a, b: a >= b,
}


def _row_matches(row, where):
    if not where:
        return True
    return all(_OPS[op](row.get(col), val) for col, op, val in where)


class Executor:
    def __init__(self, database):
        self.db = database  # a Database instance (see minidb.py)

    def execute(self, ast):
        method = getattr(self, f"_exec_{ast['type']}")
        return method(ast)

    def _exec_create_table(self, ast):
        self.db.catalog.create_table(ast["table"], ast["columns"])
        return f"Table '{ast['table']}' created."

    def _exec_insert(self, ast):
        table = self.db.get_table(ast["table"])
        rowid = table.insert(ast["values"])
        return f"Inserted rowid {rowid} into '{ast['table']}'."

    def _exec_select(self, ast):
        table = self.db.get_table(ast["table"])
        rows = [row for _, row in table.scan() if _row_matches(row, ast["where"])]
        return rows

    def _exec_delete(self, ast):
        table = self.db.get_table(ast["table"])
        to_delete = [rowid for rowid, row in table.scan() if _row_matches(row, ast["where"])]
        for rowid in to_delete:
            table.delete_rowid(rowid)
        return f"Deleted {len(to_delete)} row(s) from '{ast['table']}'."
