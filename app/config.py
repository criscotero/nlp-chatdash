from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

class Settings(BaseSettings):
    DATA_DIR: Path = Path("data")
    DOCS_DIR: Path = Path("data/raw")
    ARTIFACTS_DIR: Path = Path("data/artifacts")
    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RANDOM_STATE: int = 42
    TOPN_KEYWORDS: int = 8
    TAU: float = 0.35

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
