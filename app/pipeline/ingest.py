from __future__ import annotations
from pathlib import Path
import shutil, time
from typing import Dict, Any
from app.config import settings
from app.utils.hash import sha256_file
from app.pipeline.registry import load_registry, save_registry, is_known, register_doc
from app.pipeline.topics import build_topics_for_docs
def ingest_pdf(upload_path: Path) -> Dict[str, Any]:
    artifacts = settings.ARTIFACTS_DIR; artifacts.mkdir(parents=True, exist_ok=True)
    raw = settings.DOCS_DIR; raw.mkdir(parents=True, exist_ok=True)
    sha = sha256_file(upload_path)
    reg = load_registry(artifacts)
    if is_known(reg, sha):
        stats = build_topics_for_docs(raw, artifacts)
        return { "status": "duplicate", "sha256": sha, "stats": stats }
    stem = upload_path.stem
    target = raw / f"{stem}-{sha[:8]}.pdf"
    shutil.copy2(upload_path, target)
    meta = {"original_name": upload_path.name, "saved_as": target.name, "sha256": sha, "ingested_at": int(time.time())}
    register_doc(reg, sha, meta); save_registry(artifacts, reg)
    stats = build_topics_for_docs(raw, artifacts)
    return { "status": "ingested", "sha256": sha, "saved_as": target.name, "stats": stats }
