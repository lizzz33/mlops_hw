from __future__ import annotations

import io

import pytest

from service.feature_store import (
    FeatureStore,
    FeatureStoreError,
    encode_command,
    read_reply,
)


def test_encode_command():
    assert encode_command("MGET", "a", "b") == b"*3\r\n$4\r\nMGET\r\n$1\r\na\r\n$1\r\nb\r\n"


def test_read_reply_simple_and_bulk():
    fp = io.BytesIO(b"+PONG\r\n$5\r\nhello\r\n")
    assert read_reply(fp) == b"PONG"
    assert read_reply(fp) == b"hello"


def test_read_reply_array_with_nil():
    fp = io.BytesIO(b"*3\r\n$5\r\nfirst\r\n$-1\r\n$7\r\nsecond!\r\n")
    assert read_reply(fp) == [b"first", None, b"second!"]


def test_read_reply_error_raises():
    fp = io.BytesIO(b"-WRONGPASS invalid username-password\r\n")
    with pytest.raises(FeatureStoreError) as exc_info:
        read_reply(fp)
    assert "WRONGPASS" in str(exc_info.value)


def test_read_reply_closed_connection_raises():
    with pytest.raises(FeatureStoreError):
        read_reply(io.BytesIO(b""))


class FakeConn:
    """Отдаёт готовый ответ на execute, либо падает."""

    def __init__(self, reply=None, error=None):
        self.reply = reply
        self.error = error
        self.commands = []
        self.closed = False

    def execute(self, *args):
        self.commands.append(args)
        if self.error:
            raise self.error
        return self.reply

    def close(self):
        self.closed = True


def _store(connects):
    return FeatureStore(host="h", port=6379, password="p", _connect=lambda: connects.pop(0))


def test_resolve_mget_found_ids():
    conn = FakeConn(reply=[b"\xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82", None])
    store = _store([conn])
    assert store.resolve(["a", "missing"]) == {"a": "Привет"}
    assert conn.commands[-1] == ("MGET", "a", "missing")


def test_resolve_reconnects_after_dead_connection():
    dead = FakeConn(error=FeatureStoreError("connection reset"))
    alive = FakeConn(reply=[b"ok"])
    store = _store([dead, alive])
    assert store.resolve(["x"]) == {"x": "ok"}
    assert dead.closed is True
    # дальше работает закэшированное живое соединение
    assert store.resolve(["x"]) == {"x": "ok"}


def test_resolve_raises_after_two_failures():
    dead1 = FakeConn(error=FeatureStoreError("boom 1"))
    dead2 = FakeConn(error=FeatureStoreError("boom 2"))
    store = _store([dead1, dead2])
    with pytest.raises(FeatureStoreError) as exc_info:
        store.resolve(["x"])
    assert "boom 2" in str(exc_info.value)


def test_resolve_connect_error():
    def broken_connect():
        raise FeatureStoreError("no route to host")

    store = FeatureStore(host="h", port=6379, password="", _connect=broken_connect)
    with pytest.raises(FeatureStoreError) as exc_info:
        store.resolve(["x"])
    assert "no route to host" in str(exc_info.value)
