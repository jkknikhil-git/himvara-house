"""All settings come from the environment, so no secret lives in the code."""
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore", env_ignore_empty=True)

    database_url: str = ""
    openrouter_api_key: str = ""
    openrouter_models: str = (
        "nvidia/nemotron-3.5-super-vl:free,nvidia/nemotron-3.5-lightning:free,z-ai/glm-5.3:free")
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    hold_minutes: int = 10
    max_active_holds: int = 3
    max_nights: int = 14
    booking_window_days: int = 365

    chat_per_minute: int = 8
    chat_per_day_per_ip: int = 30
    max_tool_rounds: int = 4
    model_seconds: float = 20   # give up on one model
    hedge_seconds: float = 5    # no answer yet? ask the next model too, first answer wins
    wording_seconds: float = 12 # once rooms are known, wait this long for nicer wording
    turn_seconds: float = 32    # give up on the LLM and use the fallback
    model_cache_dir: str = ""
    chroma_dir: str = str(ROOT / "chroma_db")


settings = Settings()
HOTEL_TZ = ZoneInfo("Asia/Kolkata")
