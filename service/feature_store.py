"""База признаков (ДЗ2, доп. задание): Redis с ключами ``id -> text``.

Инференс-запрос может ссылаться на признак по идентификатору
(``@review-1`` во входном тензоре TEXT) — сервер подставляет вместо ссылки
текст из базы, и результат инференса зависит от содержимого базы.
Учётные данные передаются через Secret и приходят переменными
DB_HOST/DB_PORT/DB_PASSWORD (см. service/settings.py).

Клиент — минимальный RESP2 поверх сокета (команды AUTH/MGET/PING),
без внешних зависимостей: трогать requirements ради тестового задания
не хочется, а полноценный redis-py для двух команд избыточен.
"""

from __future__ import annotations

import logging
import socket
import threading
from typing import Sequence

from .settings import Settings

LOGGER = logging.getLogger(__name__)


class FeatureStoreError(RuntimeError):
    """База признаков недоступна или запрос завершился ошибкой."""


def encode_command(*args: str | bytes) -> bytes:
    """Собрать команду в RESP2 (массив bulk-строк)."""
    chunks = [f"*{len(args)}\r\n".encode()]
    for arg in args:
        raw = arg.encode("utf-8") if isinstance(arg, str) else arg
        chunks.append(f"${len(raw)}\r\n".encode())
        chunks.append(raw)
        chunks.append(b"\r\n")
    return b"".join(chunks)


def _read_line(fp) -> bytes:
    line = fp.readline()
    if not line:
        raise FeatureStoreError("соединение закрыто базой признаков")
    if not line.endswith(b"\r\n"):
        raise FeatureStoreError("некорректный ответ базы признаков")
    return line[:-2]


def read_reply(fp):
    """Прочитать один RESP2-ответ: bulk/строка/ошибка/массив/nil."""
    kind = fp.read(1)
    if kind in (b"+", b"-"):
        message = _read_line(fp)
        if kind == b"-":
            raise FeatureStoreError(f"база признаков ответила ошибкой: {message.decode(errors='replace')}")
        return message
    if kind in (b":", b"$", b"*"):
        header = _read_line(fp)
        try:
            size = int(header)
        except ValueError as exc:
            raise FeatureStoreError(f"некорректный ответ базы признаков: {header!r}") from exc
        if kind == b":":
            return size
        if kind == b"$":
            if size == -1:
                return None
            data = fp.read(size + 2)
            if len(data) != size + 2 or not data.endswith(b"\r\n"):
                raise FeatureStoreError("обрезанный ответ базы признаков")
            return data[:-2]
        return [read_reply(fp) for _ in range(max(size, 0))]
    raise FeatureStoreError(f"неизвестный префикс ответа {kind!r}")


class _RedisConnection:
    def __init__(self, sock: socket.socket, password: str) -> None:
        self._sock = sock
        self._fp = sock.makefile("rb")
        if password:
            self.execute("AUTH", password)

    def execute(self, *args: str | bytes):
        self._sock.sendall(encode_command(*args))
        return read_reply(self._fp)

    def close(self) -> None:
        try:
            self._fp.close()
        except OSError:  # noqa: BLE001
            pass
        try:
            self._sock.close()
        except OSError:  # noqa: BLE001
            pass


class FeatureStore:
    """Потокобезопасное ленивое подключение к Redis.

    Соединение устанавливается при первом обращении и переустанавливается
    после любой ошибки (в k8s база может подниматься позже пода сервиса).
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        password: str = "",
        connect_timeout_s: float = 3.0,
        _connect=None,
    ) -> None:
        self._host = host
        self._port = port
        self._password = password
        self._connect_timeout_s = connect_timeout_s
        self._lock = threading.Lock()
        self._conn: _RedisConnection | None = None
        self._connect_fn = _connect or self._default_connect

    @classmethod
    def from_settings(cls, settings: Settings) -> "FeatureStore":
        return cls(
            host=settings.db_host,
            port=settings.db_port,
            password=settings.db_password,
        )

    def _default_connect(self) -> _RedisConnection:
        try:
            sock = socket.create_connection(
                (self._host, self._port), timeout=self._connect_timeout_s
            )
        except OSError as exc:
            raise FeatureStoreError(
                f"не удалось подключиться к {self._host}:{self._port}: {exc}"
            ) from exc
        return _RedisConnection(sock, self._password)

    def resolve(self, feature_ids: Sequence[str]) -> dict[str, str]:
        """Вернуть ``{id: text}`` для найденных идентификаторов (MGET).

        Отсутствующие идентификаторы в результат не попадают — вызывающая
        сторона решает, считать ли это ошибкой.
        """
        with self._lock:
            # одна повторная попытка: закэшированное соединение могло умереть
            # (например, база переехала на другой под) — тогда пересоединяемся
            for attempt in (1, 2):
                try:
                    if self._conn is None:
                        self._conn = self._connect_fn()
                        LOGGER.info(
                            "База признаков подключена: %s:%s",
                            self._host,
                            self._port,
                        )
                    values = self._conn.execute("MGET", *feature_ids)
                    return {
                        feature_id: value.decode("utf-8")
                        for feature_id, value in zip(feature_ids, values)
                        if value is not None
                    }
                except (OSError, FeatureStoreError) as exc:
                    self._close_locked()
                    if attempt == 2:
                        raise FeatureStoreError(f"ошибка запроса к базе признаков: {exc}") from exc
                    LOGGER.warning(
                        "Запрос к базе признаков не прошёл (%s), пересоединяюсь", exc
                    )

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
