from collections.abc import MutableMapping, ItemsView, ValuesView
import os
import sqlite3
import tempfile
import weakref


class _Items(ItemsView):
    def __iter__(self):
        yield from self._mapping.conn.execute("SELECT key, value FROM samples")


class _Values(ValuesView):
    def __iter__(self):
        for (v,) in self._mapping.conn.execute("SELECT value FROM samples"):
            yield v


class DiskDict(MutableMapping):
    """Disk-backed str -> float mapping on SQLite."""

    def __init__(self, filename=None, cache_mb=128):
        self._temporary = filename is None
        if self._temporary:
            fd, filename = tempfile.mkstemp(suffix=".db")
            os.close(fd)
        self.filename = filename
        self.cache_mb = cache_mb

        try:
            self.conn = sqlite3.connect(filename)
        except Exception:
            if self._temporary:
                os.remove(filename)
            raise

        self._finalizer = weakref.finalize(
            self, DiskDict._cleanup, self.conn, filename, self._temporary
        )

        self.conn.execute(f"PRAGMA cache_size = -{int(cache_mb) * 1024}")
        if self._temporary:
            self.conn.execute("PRAGMA synchronous = OFF")  # durability irrelevant here
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                key   TEXT PRIMARY KEY,
                value REAL NOT NULL
            ) WITHOUT ROWID, STRICT
        """)
        self.conn.commit()

    @staticmethod
    def _cleanup(conn, filename, temporary):
        conn.close()
        if temporary:
            try:
                os.remove(filename)
            except FileNotFoundError:
                pass

    # --- core mapping protocol ---
    def __getitem__(self, key):
        row = self.conn.execute(
            "SELECT value FROM samples WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return row[0]

    def __setitem__(self, key, value):
        self.conn.execute(
            "INSERT INTO samples (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def __delitem__(self, key):
        cur = self.conn.execute("DELETE FROM samples WHERE key = ?", (key,))
        if cur.rowcount == 0:
            raise KeyError(key)

    def __contains__(self, key):
        return self.conn.execute(
            "SELECT 1 FROM samples WHERE key = ?", (key,)
        ).fetchone() is not None

    def __len__(self):
        return self.conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]

    def __iter__(self):
        for (k,) in self.conn.execute("SELECT key FROM samples"):
            yield k

    # --- fast paths (avoid one query per key) ---
    def items(self):
        return _Items(self)

    def values(self):
        return _Values(self)

    def update(self, other=(), /, **kw):
        pairs = other.items() if hasattr(other, "items") else other
        self.conn.executemany(
            "INSERT INTO samples (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            list(pairs) + list(kw.items()),
        )

    def clear(self):
        self.conn.execute("DELETE FROM samples")

    # --- lifecycle ---
    def commit(self):
        self.conn.commit()

    def close(self):
        if self._finalizer.alive:
            self.conn.commit()
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"DiskDict({self.filename!r}, {len(self):,} entries)"

    # --- copying ---
    def copy(self, filename=None):
        """Independent copy, in a new temporary file unless filename is given."""
        new = DiskDict(filename, self.cache_mb)
        self._copy_into(new)
        return new

    def _copy_into(self, other):
        # The backup only sees committed data, so commit pending writes first.
        # It replaces everything in other's file.
        self.conn.commit()
        self.conn.backup(other.conn)


class DiskDefaultDict(DiskDict):
    """Disk-backed defaultdict: missing keys are filled by default_factory()."""

    def __init__(self, default_factory=None, filename=None, cache_mb=128):
        if default_factory is not None and not callable(default_factory):
            raise TypeError("first argument must be callable or None")
        self.default_factory = default_factory
        super().__init__(filename, cache_mb)

    def _lookup(self, key):
        # Plain lookup that never inserts
        return DiskDict.__getitem__(self, key)

    # --- defaultdict behaviour ---
    def __getitem__(self, key):
        try:
            return self._lookup(key)
        except KeyError:
            return self.__missing__(key)

    def __missing__(self, key):
        if self.default_factory is None:
            raise KeyError(key)
        self[key] = self.default_factory()
        return self._lookup(key)  # what SQLite stored, e.g. 0.0 rather than 0

    # --- methods that must NOT call the factory (same as defaultdict) ---
    def get(self, key, default=None):
        try:
            return self._lookup(key)
        except KeyError:
            return default

    def pop(self, key, *default):
        if key in self:
            value = self._lookup(key)
            del self[key]
            return value
        if default:
            return default[0]
        raise KeyError(key)

    def setdefault(self, key, default=None):
        try:
            return self._lookup(key)
        except KeyError:
            self[key] = default
            return self._lookup(key)

    def __repr__(self):
        name = getattr(self.default_factory, "__name__", repr(self.default_factory))
        return f"DiskDefaultDict({name}, {self.filename!r}, {len(self):,} entries)"

    def copy(self, filename=None):
        """Independent copy with the same default_factory."""
        new = DiskDefaultDict(self.default_factory, filename, self.cache_mb)
        self._copy_into(new)
        return new

if "__main__" == __name__:
    dict = DiskDict(filename="test.db")
    dict['01101'] = 4
    dict['11111'] = 3

    print(dict)

    dict_2 = d = DiskDefaultDict(int, filename="counts.db", cache_mb=64)
    dict_2['01101'] += 1
    dict_2['01101'] += 1
    dict_2['01111'] += 1

    print(dict_2['01101'])

