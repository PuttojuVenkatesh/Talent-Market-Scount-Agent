"""Unit tests for Phase 1 configuration validation."""

import pytest
from pydantic import ValidationError

from src.config import Settings


def test_settings_loads_valid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid environment variables should populate Settings and mask secrets."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setenv("ADZUNA_COUNTRY", "IN")

    settings = Settings(_env_file=None)

    assert settings.gemini_model == "gemini-3.5-flash"
    assert settings.adzuna_country == "in"
    assert settings.request_timeout_seconds == 15.0
    assert settings.gemini_api_key.get_secret_value() == "test-gemini-key"
    assert "test-gemini-key" not in repr(settings)


def test_settings_fails_when_required_keys_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing required API keys should raise a Pydantic ValidationError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_placeholder_or_blank_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder values from .env.example or blank strings must be rejected."""
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setenv("ADZUNA_APP_ID", "   ")
    monkeypatch.setenv("ADZUNA_APP_KEY", "valid-key")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_rejects_invalid_country_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid country code or non-positive timeout should raise ValidationError."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("ADZUNA_APP_ID", "test-app-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-app-key")
    monkeypatch.setenv("ADZUNA_COUNTRY", "india")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
