from __future__ import annotations

from service.settings import Settings


def test_model_path_env_overrides_default(monkeypatch):
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_PATH", "/data/models/rubert-tiny-sentiment")
    assert Settings.from_env().model_dir == "/data/models/rubert-tiny-sentiment"


def test_model_path_wins_over_model_dir(monkeypatch):
    monkeypatch.setenv("MODEL_DIR", "/old/path")
    monkeypatch.setenv("MODEL_PATH", "/new/path")
    assert Settings.from_env().model_dir == "/new/path"


def test_model_dir_still_supported(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setenv("MODEL_DIR", "/old/path")
    assert Settings.from_env().model_dir == "/old/path"


def test_feature_store_disabled_by_default(monkeypatch):
    for name in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings.from_env()
    assert settings.feature_store_enabled is False


def test_feature_store_enabled_when_configured(monkeypatch):
    monkeypatch.setenv("DB_HOST", "feature-db")
    monkeypatch.setenv("DB_NAME", "features")
    monkeypatch.setenv("DB_USER", "sentiment")
    monkeypatch.setenv("DB_PASSWORD", "secret")
    settings = Settings.from_env()
    assert settings.feature_store_enabled is True
    assert settings.db_host == "feature-db"
    assert settings.db_port == 5432
