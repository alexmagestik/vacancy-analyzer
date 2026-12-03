"""Загрузка и валидация настроек приложения из переменных окружения / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# .env имеет приоритет только для ещё не заданных переменных окружения.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = field(repr=False)
    openai_model: str
    openai_base_url: str | None
    temperature: float
    request_timeout: int
    min_input_chars: int
    max_input_chars: int
    max_file_size_mb: int
    data_dir: Path
    db_path: Path
    max_profile_chars: int = 20_000

    @property
    def api_key_configured(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", "data"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_base_url=(os.getenv("OPENAI_BASE_URL", "").strip() or None),
        temperature=min(1.0, max(0.0, _env_float("OPENAI_TEMPERATURE", 0.1))),
        request_timeout=_env_int("OPENAI_TIMEOUT", 90, minimum=10),
        min_input_chars=_env_int("MIN_INPUT_CHARS", 50, minimum=1),
        max_input_chars=_env_int("MAX_INPUT_CHARS", 50_000, minimum=500),
        max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 10, minimum=1),
        data_dir=data_dir,
        db_path=data_dir / "analyses.db",
        max_profile_chars=_env_int("MAX_PROFILE_CHARS", 20_000, minimum=100),
    )
