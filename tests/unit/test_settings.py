"""
Unit tests for settings
"""

import pytest
from config.settings import Settings, settings


def test_settings_defaults():
    """Test default settings values"""
    assert settings.app_env == "development"
    assert settings.api_port == 8000
    assert settings.postgres_port == 5432
    assert settings.qdrant_port == 6333


def test_database_url_property():
    """Test database URL property"""
    url = settings.database_url
    assert "postgresql://" in url
    assert settings.postgres_user in url
    assert settings.postgres_db in url


def test_async_database_url_property():
    """Test async database URL property"""
    url = settings.async_database_url
    assert "postgresql+asyncpg://" in url
    assert settings.postgres_user in url


def test_cors_origins_list():
    """Test CORS origins list parsing"""
    origins = settings.cors_origins_list
    assert isinstance(origins, list)
    assert len(origins) > 0


def test_sql_echo_property():
    """Test SQL echo property"""
    # Should be False in non-debug mode or when log_level is not DEBUG
    echo = settings.sql_echo
    assert isinstance(echo, bool)

