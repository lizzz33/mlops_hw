from __future__ import annotations

import os
from dataclasses import dataclass


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:  # pragma: no cover
        raise ValueError(f"Переменная {name} должна быть целым числом, получено: {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    model_dir: str = "models/rubert-tiny-sentiment"
    model_name: str = "sentiment"
    model_version: str = "1"

    grpc_host: str = "[::]"
    grpc_port: int = 8081
    grpc_workers: int = 8
    grpc_max_message_bytes: int = 4 * 1024 * 1024

    max_batch_size: int = 32
    max_text_length: int = 512

    server_name: str = "mlops-sentiment-grpc"
    server_version: str = "0.2.0"

    # База признаков (ДЗ2, доп. задание): id -> текст для инференса.
    # Пустой host = база не настроена, ссылки @id отклоняются.
    db_host: str = ""
    db_port: int = 5432
    db_name: str = ""
    db_user: str = ""
    db_password: str = ""

    @property
    def feature_store_enabled(self) -> bool:
        return bool(self.db_host and self.db_name and self.db_user and self.db_password)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            # MODEL_PATH — основной (ДЗ2), MODEL_DIR оставлен для совместимости с ДЗ1
            model_dir=_env_str("MODEL_PATH", _env_str("MODEL_DIR", cls.model_dir)),
            model_name=_env_str("MODEL_NAME", cls.model_name),
            model_version=_env_str("MODEL_VERSION", cls.model_version),
            grpc_host=_env_str("GRPC_HOST", cls.grpc_host),
            grpc_port=_env_int("GRPC_PORT", cls.grpc_port),
            grpc_workers=_env_int("GRPC_WORKERS", cls.grpc_workers),
            grpc_max_message_bytes=_env_int("GRPC_MAX_MESSAGE_BYTES", cls.grpc_max_message_bytes),
            max_batch_size=_env_int("MAX_BATCH_SIZE", cls.max_batch_size),
            max_text_length=_env_int("MAX_TEXT_LENGTH", cls.max_text_length),
            server_name=_env_str("SERVER_NAME", cls.server_name),
            server_version=_env_str("SERVER_VERSION", cls.server_version),
            db_host=_env_str("DB_HOST", cls.db_host),
            db_port=_env_int("DB_PORT", cls.db_port),
            db_name=_env_str("DB_NAME", cls.db_name),
            db_user=_env_str("DB_USER", cls.db_user),
            db_password=_env_str("DB_PASSWORD", cls.db_password),
        )
