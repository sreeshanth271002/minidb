"""
Catalog: database-wide metadata (what tables exist, their schemas, and
where each table's B+ tree root lives). Stored in page 0 as JSON.

Table: a schema + a B+ tree, keyed by an auto-incrementing integer rowid
(exactly how SQLite tables work without an explicit INTEGER PRIMARY KEY --
the "hidden rowid").
"""

import json
import pickle
import struct
from pager import PAGE_SIZE
from bplustree import BPlusTreeDisk
from index import Index

CATALOG_PAGE = 0


class Catalog:
    def __init__(self, pager):
        self.pager = pager
        self.data = self._load()  # {"tables": {...}, "indexes": {name: {table,column,root_page}}}

    def _load(self):
        raw = self.pager.read_page(CATALOG_PAGE)
        (length,) = struct.unpack('>I', raw[:4])
        if length == 0:
            return {"tables": {}, "indexes": {}}
        data = json.loads(raw[4:4 + length].decode('utf-8'))
        data.setdefault("indexes", {})  # for .db files created before indexes existed
        return data

    def _save(self):
        payload = json.dumps(self.data).encode('utf-8')
        self.pager.write_page(CATALOG_PAGE, struct.pack('>I', len(payload)) + payload)

    def _allocate_empty_tree_page(self):
        """Shared by create_table and create_index -- both need a fresh, valid empty leaf."""
        root_page = self.pager.allocate_page()
        empty_leaf = BPlusTreeDisk.new_leaf()
        payload = pickle.dumps(empty_leaf)
        self.pager.write_page(root_page, struct.pack('>I', len(payload)) + payload)
        return root_page

    def table_exists(self, name):
        return name in self.data["tables"]

    def create_table(self, name, columns):
        """columns: list of (col_name, col_type) tuples."""
        if self.table_exists(name):
            raise ValueError(f"table '{name}' already exists")
        root_page = self._allocate_empty_tree_page()
        self.data["tables"][name] = {
            "columns": columns,
            "root_page": root_page,
            "next_rowid": 1,
        }
        self._save()

    def get_table_meta(self, name):
        if not self.table_exists(name):
            raise ValueError(f"no such table: '{name}'")
        return self.data["tables"][name]

    def set_root_page(self, name, new_root_page):
        self.data["tables"][name]["root_page"] = new_root_page
        self._save()

    def next_rowid(self, name):
        rowid = self.data["tables"][name]["next_rowid"]
        self.data["tables"][name]["next_rowid"] += 1
        self._save()
        return rowid

    def list_tables(self):
        return list(self.data["tables"].keys())

    # -- indexes ------------------------------------------------------
    def create_index(self, name, table, column):
        if name in self.data["indexes"]:
            raise ValueError(f"index '{name}' already exists")
        if not self.table_exists(table):
            raise ValueError(f"no such table: '{table}'")
        root_page = self._allocate_empty_tree_page()
        self.data["indexes"][name] = {"table": table, "column": column, "root_page": root_page}
        self._save()

    def get_indexes_for_table(self, table_name):
        """{index_name: {table, column, root_page}} for every index on this table."""
        return {n: m for n, m in self.data["indexes"].items() if m["table"] == table_name}

    def set_index_root_page(self, name, new_root_page):
        self.data["indexes"][name]["root_page"] = new_root_page
        self._save()


class Table:
    def __init__(self, catalog: Catalog, pager, name):
        self.catalog = catalog
        self.pager = pager
        self.name = name
        meta = catalog.get_table_meta(name)
        self.columns = meta["columns"]  # [(name, type), ...]

        def on_root_change(new_root):
            self.catalog.set_root_page(name, new_root)

        self.tree = BPlusTreeDisk(pager, meta["root_page"], max_keys=32,
                                   on_root_change=on_root_change)

        # One Index object per indexed column, e.g. {"name": <Index>}.
        # Simplification: this assumes at most one index per column.
        self.indexes = {}
        for idx_name, idx_meta in catalog.get_indexes_for_table(name).items():
            self.indexes[idx_meta["column"]] = Index(pager, idx_meta["root_page"], catalog, idx_name)

    def column_names(self):
        return [c[0] for c in self.columns]

    def _coerce(self, col_type, raw_value):
        if col_type == "INTEGER":
            return int(raw_value)
        if col_type == "REAL":
            return float(raw_value)
        return str(raw_value)  # TEXT

    def insert(self, values):
        if len(values) != len(self.columns):
            raise ValueError(
                f"table '{self.name}' has {len(self.columns)} columns, got {len(values)} values"
            )
        row = {}
        for (col_name, col_type), val in zip(self.columns, values):
            row[col_name] = self._coerce(col_type, val)
        rowid = self.catalog.next_rowid(self.name)
        self.tree.insert(rowid, row)
        for col, index in self.indexes.items():
            index.add(row[col], rowid)
        return rowid

    def scan(self):
        """Yield (rowid, row_dict) for every row, in rowid order."""
        return self.tree.scan_all()

    def update_row(self, rowid, row, assignments):
        """assignments: list of (col_name, new_value). Returns the updated row."""
        col_types = dict(self.columns)  # e.g. {"id": "INTEGER", "age": "INTEGER"}
        updated = dict(row)  # copy -- don't mutate the caller's dict in place
        for col, val in assignments:
            if col not in col_types:
                raise ValueError(f"no such column: '{col}'")
            updated[col] = self._coerce(col_types[col], val)
        # Same rowid, new value -- the tree's insert() already overwrites
        # an existing key rather than duplicating it (see _insert_into_leaf).
        self.tree.insert(rowid, updated)

        # If an indexed column's value changed, the index must move the
        # rowid from its old bucket to its new one -- otherwise a later
        # WHERE lookup on the OLD value would still (wrongly) find this row.
        for col, index in self.indexes.items():
            if row.get(col) != updated.get(col):
                index.remove(row.get(col), rowid)
                index.add(updated.get(col), rowid)
        return updated

    def delete_rowid(self, rowid):
        row = self.tree.search(rowid)  # need the old values to clean up indexes
        deleted = self.tree.delete(rowid)
        if deleted and row:
            for col, index in self.indexes.items():
                index.remove(row.get(col), rowid)
        return deleted