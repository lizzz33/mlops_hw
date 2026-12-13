"""База признаков (ДЗ2, доп. задание): PostgreSQL-таблица ``features(id, text)``.

Инференс-запрос может ссылаться на признак по идентификатору
(``@review-1`` во входном тензоре TEXT) — сервер подставляет вместо ссылки
текст из базы, и результат инференса зависит от содержимого базы.
Учётные данные передаются через Secret и приходят переменными
DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD (см. service/settings.py).
"""

from __future__ import annotations

import logging
import threading
from typing import Sequence

import psycopg

from .settings import Settings

LOGGER = logging.getLogger(__name__)


class FeatureStoreError(RuntimeError):
    """База признаков недоступна или запрос завершился ошибкой."""


class FeatureStore:
    """Потокобезопасное ленивое подключение к PostgreSQL.

    Соединение устанавливается при первом обращении и переустанавливается
    после любой ошибки (в k8s база может подниматься позже пода сервиса).
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        dbname: str,
        user: str,
        password: str,
        connect_timeout_s: int = 3,
    ) -> None:
        self._kwargs = {
            "host": host,
            "port": port,
            "dbname": dbname,
            "user": user,
            "password": password,
            "connect_timeout": connect_timeout_s,
        }
        self._lock = threading.Lock()
        self._conn: psycopg.Connection | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "FeatureStore":
        return cls(
            host=settings.db_host,
            port=settings.db_port,
            dbname=settings.db_name,
            user=settings.db_user,
            password=settings.db_password,
        )

    def resolve(self, feature_ids: Sequence[str]) -> dict[str, str]:
        """Вернуть ``{id: text}`` для найденных идентификаторов.

        Отсутствующие идентификаторы в результат не попадают — вызывающая
        сторона решает, считать ли это ошибкой.
        """
        with self._lock:
            # одна повторная попытка: закэшированное соединение могло умереть
            # (например, база переехала на другой под) — тогда пересоединяемся
            for attempt in (1, 2):
                try:
                    if self._conn is None:
                        self._conn = psycopg.connect(autocommit=True, **self._kwargs)
                        LOGGER.info(
                            "База признаков подключена: %s:%s/%s",
                            self._kwargs["host"],
                            self._kwargs["port"],
                            self._kwargs["dbname"],
                        )
                    with self._conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, text FROM features WHERE id = ANY(%s)",
                            (list(feature_ids),),
                        )
                        return {row[0]: row[1] for row in cur.fetchall()}
                except psycopg.Error as exc:
                    self._close_locked()
                    if attempt == 2:
                        raise FeatureStoreError(
                            f"ошибка запроса к базе признаков: {exc}"
                        ) from exc
                    LOGGER.warning(
                        "Запрос к базе признаков не прошёл (%s), пересоединяюсь", exc
                    )

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._conn = None
