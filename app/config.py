from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv(override=True)
class Settings(BaseSettings):
    DATA_DIR: Path = Path("data")
    DOCS_DIR: Path = Path("data/raw")
    DOCS_DIR_INIT: Path = Path("data/docs")
    ARTIFACTS_DIR: Path = Path("data/artifacts")
    MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    RANDOM_STATE: int = 42
    TOPN_KEYWORDS: int = 8
    TAU: float = 0.35
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")


    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
