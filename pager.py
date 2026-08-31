"""
Pager: the lowest layer. Turns a single file on disk into an array of
fixed-size pages, addressed by page number (0, 1, 2, ...).

This mirrors how SQLite/Postgres/MySQL(InnoDB) work: nothing above this
layer ever does a raw file seek. Everything talks in "give me page N" /
"write this data to page N". That's what lets the B+ tree layer treat
disk pages the same way our earlier in-memory version treated Python
object references -- a page number IS a pointer, it just survives a
process restart.

Page 0 is reserved for the database header / catalog (table metadata).
"""

import os

PAGE_SIZE = 4096


class Pager:
    def __init__(self, filename):
        self.filename = filename
        is_new = not os.path.exists(filename)
        # r+b requires the file to exist, so create it first if needed
        if is_new:
            open(filename, 'wb').close()
        self.file = open(filename, 'r+b')

        self.file.seek(0, os.SEEK_END)
        file_size = self.file.tell()
        self.num_pages = file_size // PAGE_SIZE

        if is_new:
            # Reserve page 0 for the header/catalog immediately.
            self.write_page(0, b'')

        self.read_count = 0  # instrumentation: lets us prove the index actually helps

    def read_page(self, page_num):
        """Return exactly PAGE_SIZE bytes for the given page."""
        self.read_count += 1
        if page_num >= self.num_pages:
            raise IndexError(f"page {page_num} does not exist (num_pages={self.num_pages})")
        self.file.seek(page_num * PAGE_SIZE)
        data = self.file.read(PAGE_SIZE)
        if len(data) < PAGE_SIZE:  # can happen on a truncated/last page
            data = data + b'\x00' * (PAGE_SIZE - len(data))
        return data

    def write_page(self, page_num, data):
        """Write data to a page, zero-padded to PAGE_SIZE. Extends the file if needed."""
        if len(data) > PAGE_SIZE:
            raise ValueError(f"data ({len(data)} bytes) exceeds PAGE_SIZE ({PAGE_SIZE})")
        data = data + b'\x00' * (PAGE_SIZE - len(data))
        self.file.seek(page_num * PAGE_SIZE)
        self.file.write(data)
        self.file.flush()
        os.fsync(self.file.fileno())  # actually persist to disk, not just OS cache
        if page_num >= self.num_pages:
            self.num_pages = page_num + 1

    def allocate_page(self):
        """Reserve a brand new page and return its page number."""
        page_num = self.num_pages
        self.write_page(page_num, b'')
        return page_num

    def close(self):
        self.file.close()