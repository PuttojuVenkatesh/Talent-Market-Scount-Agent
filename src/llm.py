"""Factory helper for creating configured Google Gemini chat models."""

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings, get_settings


def get_chat_model(
    *,
    settings: Settings | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Instantiate a Gemini chat model configured from environment settings.

    Args:
        settings: Optional Settings override. Uses cached get_settings() by default.
        temperature: Optional sampling temperature. Left unset (None) by default
            so newer Gemini models that enforce fixed sampling defaults do not
            emit warnings.

    Returns:
        Configured ChatGoogleGenerativeAI instance.
    """
    active_settings = settings or get_settings()
    kwargs: dict[str, Any] = {
        "model": active_settings.gemini_model,
        "api_key": active_settings.gemini_api_key.get_secret_value(),
        "max_retries": 2,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)
