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
from index import Index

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
    "UPDATE", "SET", "ORDER", "BY", "ASC", "DESC", "LIMIT",
    "COUNT", "SUM", "AVG", "GROUP",
    "INDEX", "ON",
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
        if kind == "UPDATE":
            return self.parse_update()
        raise SyntaxError(f"unexpected statement start: {self.peek()}")

    def parse_create(self):
        self.expect("CREATE")
        if self.peek()[0] == "INDEX":
            return self.parse_create_index()
        self.expect("TABLE")
        return self.parse_create_table()

    def parse_create_table(self):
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

    def parse_create_index(self):
        self.expect("INDEX")
        name = self.expect("ID")[1]
        self.expect("ON")
        table = self.expect("ID")[1]
        self.expect("OP")  # (
        column = self.expect("ID")[1]
        self.expect("OP")  # )
        self._skip_semicolon()
        return {"type": "create_index", "name": name, "table": table, "column": column}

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
        columns = self._parse_column_list()
        self.expect("FROM")
        table = self.expect("ID")[1]
        where = self._maybe_parse_where()
        group_by = self._maybe_parse_group_by()
        order_by = self._maybe_parse_order_by()
        limit = self._maybe_parse_limit()
        self._skip_semicolon()
        return {
            "type": "select", "table": table, "columns": columns,
            "where": where, "group_by": group_by,
            "order_by": order_by, "limit": limit,
        }

    def _parse_column_list(self):
        """
        Either '*', or a comma-separated list of plain columns and/or
        aggregate calls like COUNT(*), SUM(age), AVG(age).
        Returns a list of dicts: {"kind": "star"} | {"kind": "column", "name": ...}
        | {"kind": "agg", "func": ..., "arg": ...}
        """
        if self.peek() == ("OP", "*"):
            self.advance()
            return [{"kind": "star"}]
        columns = [self._parse_column_item()]
        while self.peek() == ("OP", ","):
            self.advance()
            columns.append(self._parse_column_item())
        return columns

    def _parse_column_item(self):
        if self.peek()[0] in ("COUNT", "SUM", "AVG"):
            func = self.advance()[0]
            self.expect("OP")  # (
            if func == "COUNT" and self.peek() == ("OP", "*"):
                self.advance()
                arg = "*"
            else:
                arg = self.expect("ID")[1]
            self.expect("OP")  # )
            return {"kind": "agg", "func": func, "arg": arg}
        col = self.expect("ID")[1]
        return {"kind": "column", "name": col}

    def _maybe_parse_group_by(self):
        if self.peek()[0] != "GROUP":
            return None
        self.advance()
        self.expect("BY")
        return self.expect("ID")[1]

    def _maybe_parse_order_by(self):
        if self.peek()[0] != "ORDER":
            return None
        self.advance()
        self.expect("BY")
        col = self.expect("ID")[1]
        direction = "ASC"
        if self.peek()[0] in ("ASC", "DESC"):
            direction = self.advance()[0]
        return (col, direction)

    def _maybe_parse_limit(self):
        if self.peek()[0] != "LIMIT":
            return None
        self.advance()
        n = self.expect("NUMBER")[1]
        return int(n)

    def parse_delete(self):
        self.expect("DELETE")
        self.expect("FROM")
        table = self.expect("ID")[1]
        where = self._maybe_parse_where()
        self._skip_semicolon()
        return {"type": "delete", "table": table, "where": where}

    def parse_update(self):
        self.expect("UPDATE")
        table = self.expect("ID")[1]
        self.expect("SET")
        assignments = [self._parse_assignment()]
        while self.peek() == ("OP", ","):
            self.advance()
            assignments.append(self._parse_assignment())
        where = self._maybe_parse_where()
        self._skip_semicolon()
        return {"type": "update", "table": table, "set": assignments, "where": where}

    def _parse_assignment(self):
        col = self.expect("ID")[1]
        self.expect("OP")  # =
        value = self._parse_literal()
        return (col, value)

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


def _agg_label(c):
    """The column heading shown for an aggregate, e.g. 'COUNT(*)' or 'SUM(age)'."""
    if c["func"] == "COUNT":
        return "COUNT(*)"
    return f"{c['func']}({c['arg']})"


def _compute_agg(c, rows):
    if c["func"] == "COUNT":
        return len(rows)
    values = [row.get(c["arg"]) for row in rows if row.get(c["arg"]) is not None]
    if c["func"] == "SUM":
        return sum(values)
    if c["func"] == "AVG":
        return sum(values) / len(values) if values else None


class Executor:
    def __init__(self, database):
        self.db = database  # a Database instance (see minidb.py)

    def execute(self, ast):
        method = getattr(self, f"_exec_{ast['type']}")
        return method(ast)

    def _scan_matches(self, table, where):
        """
        Return [(rowid, row), ...] for rows matching `where`.

        Fast path: if the FIRST condition is an equality (`col = val`) on an
        indexed column, use the index for an O(log n) lookup instead of
        scanning every row, then apply any remaining conditions to just
        that smaller set.
        Fallback: no usable index -- full table scan, as before.
        """
        if where:
            for i, (col, op, val) in enumerate(where):
                if op == "=" and col in table.indexes:
                    rowids = table.indexes[col].lookup(val)
                    remaining = where[:i] + where[i + 1:]
                    matches = []
                    for rowid in rowids:
                        row = table.tree.search(rowid)
                        if row is not None and _row_matches(row, remaining):
                            matches.append((rowid, row))
                    return matches
        return [(rowid, row) for rowid, row in table.scan() if _row_matches(row, where)]

    def _exec_create_table(self, ast):
        self.db.catalog.create_table(ast["table"], ast["columns"])
        return f"Table '{ast['table']}' created."

    def _exec_create_index(self, ast):
        table = self.db.get_table(ast["table"])  # raises if the table doesn't exist
        self.db.catalog.create_index(ast["name"], ast["table"], ast["column"])

        # Populate the new index from whatever rows already exist -- an
        # index created on a non-empty table isn't useful until it reflects
        # the current data, same as a real CREATE INDEX ... on an existing table.
        idx_meta = self.db.catalog.get_indexes_for_table(ast["table"])[ast["name"]]
        new_index = Index(self.db.pager, idx_meta["root_page"], self.db.catalog, ast["name"])
        for rowid, row in table.scan():
            new_index.add(row.get(ast["column"]), rowid)

        self.db.invalidate_table(ast["table"])  # next get_table() picks up the new index
        return f"Index '{ast['name']}' created on {ast['table']}({ast['column']})."

    def _exec_insert(self, ast):
        table = self.db.get_table(ast["table"])
        rowid = table.insert(ast["values"])
        return f"Inserted rowid {rowid} into '{ast['table']}'."

    def _exec_select(self, ast):
        table = self.db.get_table(ast["table"])
        rows = [row for _, row in self._scan_matches(table, ast["where"])]
        columns = ast["columns"]
        group_by = ast["group_by"]

        if group_by:
            projected = self._select_grouped(rows, columns, group_by, ast["order_by"])
        else:
            projected = self._select_flat(rows, columns, ast["order_by"])

        if ast["limit"] is not None:
            projected = projected[:ast["limit"]]
        return projected

    def _select_flat(self, rows, columns, order_by):
        """The non-GROUP-BY path: either every row, or one aggregate row."""
        if order_by:
            col, direction = order_by
            rows.sort(key=lambda r: r.get(col), reverse=(direction == "DESC"))

        if columns[0]["kind"] == "star":
            return rows
        if any(c["kind"] == "agg" for c in columns):
            row_out = {}
            for c in columns:
                if c["kind"] != "agg":
                    raise ValueError("cannot mix aggregate and plain columns without GROUP BY")
                row_out[_agg_label(c)] = _compute_agg(c, rows)
            return [row_out]  # one aggregate over the whole result -> exactly one row
        return [{c["name"]: row.get(c["name"]) for c in columns} for row in rows]

    def _select_grouped(self, rows, columns, group_by, order_by):
        """GROUP BY: bucket rows by the group column's value, then aggregate per bucket."""
        buckets = {}
        for row in rows:
            key = row.get(group_by)
            buckets.setdefault(key, []).append(row)

        projected = []
        for key, group_rows in buckets.items():
            row_out = {}
            for c in columns:
                if c["kind"] == "agg":
                    row_out[_agg_label(c)] = _compute_agg(c, group_rows)
                elif c["kind"] == "column" and c["name"] == group_by:
                    row_out[c["name"]] = key
                else:
                    # e.g. SELECT name, age FROM ... GROUP BY name -- `age` isn't
                    # well-defined per group without an aggregate wrapped around it,
                    # so (like real SQL) we reject it rather than silently pick one.
                    raise ValueError(
                        f"column '{c.get('name', '*')}' must be the GROUP BY column "
                        f"or wrapped in COUNT/SUM/AVG"
                    )
            projected.append(row_out)

        if order_by:
            # Note: can only ORDER BY the group column or an agg's own label here
            # (e.g. 'name'), not an arbitrary aggregate expression like COUNT(*) --
            # our parser only captures a plain column name for ORDER BY.
            col, direction = order_by
            projected.sort(key=lambda r: r.get(col), reverse=(direction == "DESC"))
        return projected

    def _exec_update(self, ast):
        table = self.db.get_table(ast["table"])
        matches = self._scan_matches(table, ast["where"])
        for rowid, row in matches:
            table.update_row(rowid, row, ast["set"])
        return f"Updated {len(matches)} row(s) in '{ast['table']}'."

    def _exec_delete(self, ast):
        table = self.db.get_table(ast["table"])
        matches = self._scan_matches(table, ast["where"])
        for rowid, row in matches:
            table.delete_rowid(rowid)
        return f"Deleted {len(matches)} row(s) from '{ast['table']}'."