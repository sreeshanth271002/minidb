"""
Secondary Index: a second B+ tree that lets WHERE lookups on a
non-primary-key column skip the full table scan.

The main table's tree is keyed by rowid (1, 2, 3, ...). An index on
`name` is keyed by the NAME VALUE itself ("Alice", "Bob", ...), and its
leaf values are LISTS OF ROWIDS -- because many rows can share the same
name, but a B+ tree key must be unique, so we push the "many rows, one
value" problem into the value side instead.

    index.lookup("Alice")  ->  [1, 3, 6]   (rowids of every Alice row)

Then the caller fetches those specific rows from the main tree by rowid
-- O(log n) to find the rowids, O(log n) per row to fetch it, instead of
O(n) to scan the whole table.
"""

from bplustree import BPlusTreeDisk


class Index:
    def __init__(self, pager, root_page, catalog, index_name):
        self.pager = pager
        self.catalog = catalog
        self.index_name = index_name

        def on_root_change(new_root):
            # Keep the catalog's record of this index's root page in sync,
            # exactly like Table does for its own tree.
            self.catalog.set_index_root_page(index_name, new_root)

        self.tree = BPlusTreeDisk(pager, root_page, max_keys=32, on_root_change=on_root_change)

    def add(self, value, rowid):
        """Record that `rowid` has this `value` in the indexed column."""
        rowids = self.tree.search(value) or []
        if rowid not in rowids:
            rowids.append(rowid)
        self.tree.insert(value, rowids)

    def remove(self, value, rowid):
        """Undo add(): called when a row is deleted or its indexed column changes."""
        rowids = self.tree.search(value)
        if not rowids:
            return
        if rowid in rowids:
            rowids.remove(rowid)
        if rowids:
            self.tree.insert(value, rowids)
        else:
            self.tree.delete(value)  # no rows left with this value -- drop the key entirely

    def lookup(self, value):
        """Every rowid whose indexed column equals `value`."""
        return self.tree.search(value) or []