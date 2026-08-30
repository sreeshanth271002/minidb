"""
Disk-backed B+ Tree.

Same core algorithm as an in-memory B+ tree (insert/split/search/range),
but:
  - Nodes are identified by PAGE NUMBER, not Python object references.
  - Nodes are serialized (pickle) to bytes and read/written through the Pager.
  - Instead of each node storing a `.parent` pointer (awkward to keep
    correct across process restarts), we collect the root->leaf PATH
    during descent and use that to propagate splits upward. This is the
    standard approach for on-disk B+ trees.

Simplification vs. a real DB: we split based on KEY COUNT (`max_keys`),
not on serialized byte size. A real database splits a page when the
*bytes* no longer fit, because rows have variable size. We keep max_keys
modest so pickled nodes comfortably fit in one 4096-byte page.
"""

import pickle
import struct
from pager import Pager, PAGE_SIZE

NULL_PAGE = -1  # sentinel meaning "no page" (e.g. end of leaf chain)


def _serialize(node: dict) -> bytes:
    payload = pickle.dumps(node)
    if len(payload) + 4 > PAGE_SIZE:
        raise ValueError(
            f"Node serialized to {len(payload)} bytes, doesn't fit in a "
            f"{PAGE_SIZE}-byte page. Lower `max_keys` or shrink row size."
        )
    return struct.pack('>I', len(payload)) + payload


def _deserialize(data: bytes) -> dict:
    (length,) = struct.unpack('>I', data[:4])
    return pickle.loads(data[4:4 + length])


class BPlusTreeDisk:
    def __init__(self, pager: Pager, root_page: int, max_keys: int = 32,
                 on_root_change=None):
        self.pager = pager
        self.root_page = root_page
        self.max_keys = max_keys
        # Called when a split creates a new root, so the catalog (which
        # persists "this table's root is page X") can be kept in sync.
        self.on_root_change = on_root_change

    # -- node I/O ---------------------------------------------------
    def _read(self, page_num):
        return _deserialize(self.pager.read_page(page_num))

    def _write(self, page_num, node):
        self.pager.write_page(page_num, _serialize(node))

    @staticmethod
    def new_leaf():
        return {"is_leaf": True, "keys": [], "values": [], "next_leaf": NULL_PAGE}

    @staticmethod
    def new_internal():
        return {"is_leaf": False, "keys": [], "children": []}

    # -- search -------------------------------------------------------
    def _find_leaf_path(self, key):
        """Return [root_page, ..., leaf_page] -- the path taken to find `key`."""
        path = [self.root_page]
        node = self._read(self.root_page)
        while not node["is_leaf"]:
            i = 0
            while i < len(node["keys"]) and key >= node["keys"][i]:
                i += 1
            next_page = node["children"][i]
            path.append(next_page)
            node = self._read(next_page)
        return path

    def search(self, key):
        path = self._find_leaf_path(key)
        leaf = self._read(path[-1])
        for i, k in enumerate(leaf["keys"]):
            if k == key:
                return leaf["values"][i]
        return None

    def range_query(self, start_key, end_key):
        """All (key, value) pairs with start_key <= key <= end_key, via the leaf chain."""
        path = self._find_leaf_path(start_key)
        leaf_page = path[-1]
        result = []
        while leaf_page != NULL_PAGE:
            leaf = self._read(leaf_page)
            for i, k in enumerate(leaf["keys"]):
                if k > end_key:
                    return result
                if k >= start_key:
                    result.append((k, leaf["values"][i]))
            leaf_page = leaf["next_leaf"]
        return result

    def scan_all(self):
        """Walk every leaf left-to-right. Used for full table scans."""
        node = self._read(self.root_page)
        page = self.root_page
        while not node["is_leaf"]:
            page = node["children"][0]
            node = self._read(page)
        result = []
        while page != NULL_PAGE:
            leaf = self._read(page)
            result.extend(zip(leaf["keys"], leaf["values"]))
            page = leaf["next_leaf"]
        return result

    # -- insert ---------------------------------------------------------
    def insert(self, key, value):
        path = self._find_leaf_path(key)
        leaf_page = path[-1]
        leaf = self._read(leaf_page)
        self._insert_into_leaf(leaf, key, value)
        self._write(leaf_page, leaf)

        if len(leaf["keys"]) > self.max_keys:
            self._split_leaf(leaf_page, leaf, path[:-1])

    @staticmethod
    def _insert_into_leaf(leaf, key, value):
        keys = leaf["keys"]
        i = 0
        while i < len(keys) and keys[i] < key:
            i += 1
        if i < len(keys) and keys[i] == key:
            leaf["values"][i] = value  # overwrite
            return
        keys.insert(i, key)
        leaf["values"].insert(i, value)

    def _split_leaf(self, leaf_page, leaf, ancestor_path):
        mid = len(leaf["keys"]) // 2

        new_leaf = self.new_leaf()
        new_leaf["keys"] = leaf["keys"][mid:]
        new_leaf["values"] = leaf["values"][mid:]
        new_leaf["next_leaf"] = leaf["next_leaf"]

        leaf["keys"] = leaf["keys"][:mid]
        leaf["values"] = leaf["values"][:mid]

        new_page = self.pager.allocate_page()
        leaf["next_leaf"] = new_page

        self._write(leaf_page, leaf)
        self._write(new_page, new_leaf)

        split_key = new_leaf["keys"][0]  # copied up (leaf keeps its own copy)
        self._insert_into_parent(leaf_page, split_key, new_page, ancestor_path)

    def _split_internal(self, node_page, node, ancestor_path):
        mid = len(node["keys"]) // 2
        split_key = node["keys"][mid]  # moves up, does not stay in either half

        new_node = self.new_internal()
        new_node["keys"] = node["keys"][mid + 1:]
        new_node["children"] = node["children"][mid + 1:]

        node["keys"] = node["keys"][:mid]
        node["children"] = node["children"][:mid + 1]

        new_page = self.pager.allocate_page()
        self._write(node_page, node)
        self._write(new_page, new_node)

        self._insert_into_parent(node_page, split_key, new_page, ancestor_path)

    def _insert_into_parent(self, left_page, key, right_page, ancestor_path):
        if not ancestor_path:
            # left_page was the root -> grow the tree by one level
            new_root = self.new_internal()
            new_root["keys"] = [key]
            new_root["children"] = [left_page, right_page]
            new_root_page = self.pager.allocate_page()
            self._write(new_root_page, new_root)
            self.root_page = new_root_page
            if self.on_root_change:
                self.on_root_change(new_root_page)
            return

        parent_page = ancestor_path[-1]
        parent = self._read(parent_page)
        i = parent["children"].index(left_page)
        parent["keys"].insert(i, key)
        parent["children"].insert(i + 1, right_page)
        self._write(parent_page, parent)

        if len(parent["keys"]) > self.max_keys:
            self._split_internal(parent_page, parent, ancestor_path[:-1])

    # -- delete -----------------------------------------------------------
    def delete(self, key):
        """
        Remove `key`. Simplification: we don't merge/redistribute underflowed
        nodes (real DBs do, to keep the tree balanced and dense). Keys just
        get removed from their leaf. Good enough to learn on; a fun exercise
        is to add sibling-merging yourself.
        """
        path = self._find_leaf_path(key)
        leaf_page = path[-1]
        leaf = self._read(leaf_page)
        for i, k in enumerate(leaf["keys"]):
            if k == key:
                del leaf["keys"][i]
                del leaf["values"][i]
                self._write(leaf_page, leaf)
                return True
        return False
