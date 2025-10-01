from pathlib import Path
from app.config import settings
def ensure_dirs():
    for p in (settings.DATA_DIR, settings.DOCS_DIR, settings.ARTIFACTS_DIR):
        Path(p).mkdir(parents=True, exist_ok=True)
