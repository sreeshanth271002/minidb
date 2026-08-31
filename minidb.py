"""
minidb: ties every layer together and gives you something runnable.

    Pager (disk pages)
      -> BPlusTreeDisk (indexed storage)
        -> Catalog / Table (schema + rows)
          -> sql_engine (parse SQL -> execute against Table)

Usage:
    python minidb.py mydata.db          # opens/creates mydata.db, starts a REPL
"""

import sys
from pager import Pager
from catalog import Catalog, Table
from sql_engine import parse_sql, Executor


class Database:
    def __init__(self, filename):
        self.pager = Pager(filename)
        self.catalog = Catalog(self.pager)
        self._table_cache = {}

    def get_table(self, name):
        # Re-fetch from catalog each time in case root_page changed (split
        # grew a new root) -- keeps the Table's tree pointed at the truth.
        if name not in self._table_cache or self._stale(name):
            self._table_cache[name] = Table(self.catalog, self.pager, name)
        return self._table_cache[name]

    def _stale(self, name):
        cached_root = self._table_cache[name].tree.root_page
        current_root = self.catalog.get_table_meta(name)["root_page"]
        return cached_root != current_root

    def invalidate_table(self, name):
        """Force the next get_table(name) to rebuild -- used after CREATE INDEX
        so the cached Table picks up the new index instead of an old one without it."""
        self._table_cache.pop(name, None)

    def execute(self, sql):
        ast = parse_sql(sql)
        return Executor(self).execute(ast)

    def close(self):
        self.pager.close()


def print_rows(rows):
    if not rows:
        print("(0 rows)")
        return
    cols = list(rows[0].keys())
    widths = [max(len(c), max((len(str(r[c])) for r in rows), default=0)) for c in cols]
    header = " | ".join(c.ljust(w) for c, w in zip(cols, widths))
    print(header)
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(" | ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
    print(f"({len(rows)} row{'s' if len(rows) != 1 else ''})")


def repl(filename):
    db = Database(filename)
    print(f"minidb -- connected to {filename}")
    print("Type SQL statements ending in ';'. Ctrl-D or 'exit;' to quit.\n")
    buffer = ""
    try:
        while True:
            prompt = "minidb> " if not buffer else "     -> "
            try:
                line = input(prompt)
            except EOFError:
                break
            buffer += " " + line
            if ";" not in buffer:
                continue
            stmt, buffer = buffer.split(";", 1)
            stmt = stmt.strip()
            if not stmt:
                continue
            if stmt.lower() == "exit":
                break
            try:
                result = db.execute(stmt + ";")
                if isinstance(result, list):
                    print_rows(result)
                else:
                    print(result)
            except Exception as e:
                print(f"Error: {e}")
    finally:
        db.close()
        print("\nGoodbye.")


if __name__ == "__main__":
    filename = sys.argv[1] if len(sys.argv) > 1 else "minidb.db"
    repl(filename)