"""Tiny sqlite3-compatible wrapper around psycopg so the same SQL runs on SQLite (local) and
Postgres (Neon, for serverless deployments where local files don't persist)."""
from __future__ import annotations

from typing import Any, Iterable

import psycopg


class Row:
    """Behaves like sqlite3.Row: index by position or column name, dict(row) works."""

    __slots__ = ("_v", "_i")

    def __init__(self, values: Iterable[Any], index: dict[str, int]):
        self._v = tuple(values)
        self._i = index

    def __getitem__(self, key: int | str) -> Any:
        return self._v[key] if isinstance(key, int) else self._v[self._i[key]]

    def keys(self) -> list[str]:
        return list(self._i)

    def __iter__(self):
        return iter(self._v)

    def __len__(self) -> int:
        return len(self._v)


def _row_factory(cursor: psycopg.Cursor):
    index = {d.name: i for i, d in enumerate(cursor.description or [])}
    return lambda values: Row(values, index)


def to_pg(sql: str) -> str:
    return sql.replace("IS NOT ?", "IS DISTINCT FROM ?").replace("?", "%s")


class PgConnection:
    def __init__(self, url: str):
        self.url = url
        self._conn: psycopg.Connection | None = None

    def _get(self) -> psycopg.Connection:
        if self._conn is None or self._conn.closed or self._conn.broken:
            self._conn = psycopg.connect(self.url, autocommit=True, row_factory=_row_factory,
                                         prepare_threshold=None, connect_timeout=20)
        return self._conn

    def execute(self, sql: str, args: Iterable[Any] = ()):
        query = to_pg(sql)
        for attempt in (0, 1):
            try:
                return self._get().execute(query, tuple(args))
            except psycopg.OperationalError:
                self._conn = None
                if attempt:
                    raise
        raise RuntimeError("unreachable")

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]):
        cur = self._get().cursor()
        cur.executemany(to_pg(sql), [tuple(s) for s in seq])
        return cur

    def executescript(self, script: str) -> None:
        for stmt in (s.strip() for s in script.split(";")):
            if stmt:
                self.execute(stmt)

    def commit(self) -> None:  # autocommit
        pass

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
