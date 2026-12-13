from __future__ import annotations

import pytest
import psycopg

from service import feature_store
from service.feature_store import FeatureStore, FeatureStoreError


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql, params):
        self.executed = (sql, params)

    def fetchall(self):
        return self._rows


class FakeConn:
    """Либо отдаёт rows, либо падает psycopg-ошибкой при первом обращении."""

    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def cursor(self):
        if isinstance(self.rows, Exception):
            raise self.rows
        return FakeCursor(self.rows)

    def close(self):
        self.closed = True


def _store(connects):
    def fake_connect(**kwargs):
        return connects.pop(0)

    pytest.MonkeyPatch().setattr(feature_store.psycopg, "connect", fake_connect)
    return FeatureStore(
        host="h", port=5432, dbname="d", user="u", password="p"
    )


def test_resolve_found_ids():
    store = _store([FakeConn([("a", "текст A"), ("b", "текст B")])])
    assert store.resolve(["a", "b", "zzz"]) == {"a": "текст A", "b": "текст B"}


def test_resolve_reconnects_after_dead_connection():
    # первое соединение «умерло» (ошибка psycopg), вторее живое
    dead = FakeConn(psycopg.OperationalError("terminating connection"))
    alive = FakeConn([("review-1", "Превосходно!")])
    store = _store([dead, alive])
    assert store.resolve(["review-1"]) == {"review-1": "Превосходно!"}
    assert dead.closed is True
    # дальше работает закэшированное живое соединение
    assert store.resolve(["review-1"]) == {"review-1": "Превосходно!"}


def test_resolve_raises_after_two_failures():
    dead1 = FakeConn(psycopg.OperationalError("boom 1"))
    dead2 = FakeConn(psycopg.OperationalError("boom 2"))
    store = _store([dead1, dead2])
    with pytest.raises(FeatureStoreError) as exc_info:
        store.resolve(["x"])
    assert "boom 2" in str(exc_info.value)
