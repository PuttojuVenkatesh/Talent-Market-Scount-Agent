"""Application configuration loaded and validated from environment variables."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PLACEHOLDER_VALUES = {
    "your_gemini_api_key_here",
    "your_adzuna_app_id_here",
    "your_adzuna_app_key_here",
}


class Settings(BaseSettings):
    """Typed application settings validated at startup.

    Reading configuration through Pydantic BaseSettings ensures missing or
    malformed environment variables fail loudly before the agent starts.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr = Field(
        ...,
        description="Google Gemini API key used by LangChain chat models.",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model identifier for agent reasoning and structured output.",
    )

    adzuna_app_id: SecretStr = Field(
        ...,
        description="Adzuna developer application ID.",
    )
    adzuna_app_key: SecretStr = Field(
        ...,
        description="Adzuna developer application key.",
    )
    adzuna_country: str = Field(
        default="us",
        description="Default two-letter Adzuna country code (e.g., us, in, gb).",
    )

    request_timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=60,
        description="HTTP timeout in seconds for external jobs API requests.",
    )

    @field_validator("gemini_api_key", "adzuna_app_id", "adzuna_app_key")
    @classmethod
    def validate_non_empty_secret(cls, value: SecretStr) -> SecretStr:
        """Reject blank strings or unedited .env.example placeholder values."""
        raw = value.get_secret_value().strip()
        if not raw or raw in PLACEHOLDER_VALUES:
            raise ValueError(
                "API credential cannot be empty or an unedited placeholder value."
            )
        return SecretStr(raw)

    @field_validator("adzuna_country")
    @classmethod
    def validate_country_code(cls, value: str) -> str:
        """Normalize and validate the two-letter Adzuna country code."""
        normalized = value.strip().lower()
        if len(normalized) != 2 or not normalized.isalpha():
            raise ValueError("ADZUNA_COUNTRY must be a 2-letter ISO code (e.g., us, in, gb).")
        return normalized


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from .env and OS environment."""
    return Settings()


if __name__ == "__main__":
    try:
        loaded = get_settings()
        print("Configuration loaded successfully:")
        print(f"  GEMINI_MODEL            = {loaded.gemini_model}")
        print(f"  GEMINI_API_KEY          = {loaded.gemini_api_key}")
        print(f"  ADZUNA_APP_ID           = {loaded.adzuna_app_id}")
        print(f"  ADZUNA_APP_KEY          = {loaded.adzuna_app_key}")
        print(f"  ADZUNA_COUNTRY          = {loaded.adzuna_country}")
        print(f"  REQUEST_TIMEOUT_SECONDS = {loaded.request_timeout_seconds}")
    except Exception as exc:
        print(f"Configuration error: {exc}")
        print("Tip: Copy .env.example to .env and fill in your real Gemini and Adzuna keys.")
        raise SystemExit(1)
