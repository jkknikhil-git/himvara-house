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
    # Comma-separated. Each Groq model has its own free limit, so two of them double the capacity.
    groq_model: str = "openai/gpt-oss-120b,openai/gpt-oss-20b"

    google_doc: str = ""          # link or id of the brochure Doc; empty = use data/brochure
    brochure_minutes: float = 3

    hold_minutes: int = 10
    max_active_holds: int = 3
    max_nights: int = 14
    booking_window_days: int = 365

    chat_per_minute: int = 8
    chat_per_day_per_ip: int = 30
    max_tool_rounds: int = 4
    model_seconds: float = 20   # give up on one model
    hedge_seconds: float = 4    # no answer yet? ask the next model too, first answer wins
    patience_seconds: float = 9 # if every model is busy, wait this long for the first one back
    wording_seconds: float = 12 # once rooms are known, wait this long for nicer wording
    turn_seconds: float = 32    # give up on the LLM and use the fallback
    model_cache_dir: str = ""
    chroma_dir: str = str(ROOT / "chroma_db")


settings = Settings()
HOTEL_TZ = ZoneInfo("Asia/Kolkata")
