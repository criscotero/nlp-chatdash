from __future__ import annotations
from pathlib import Path
import shutil, time
from typing import Sequence, Dict, Any, List
from pathlib import Path
from app.config import settings
from app.utils.hash import sha256_file
from app.pipeline.registry import load_registry, save_registry, is_known, register_doc
from app.pipeline.topics import build_topics_for_docs
from app.pipeline.log_utils import bump, log_ingest_event, log_query_event



def ingest_many(paths: Sequence[Path]) -> Dict[str, Any]:
    """
    Ingest multiple PDFs:
      - dedup by sha256
      - copy into DOCS_DIR with '-{sha8}.pdf'
      - update registry
      - rebuild topics ONCE (faster than per-file)
    Returns: {saved, skipped, added_paths, stats}
    """
    artifacts = settings.ARTIFACTS_DIR; artifacts.mkdir(parents=True, exist_ok=True)
    raw = settings.DOCS_DIR; raw.mkdir(parents=True, exist_ok=True)

    reg = load_registry(artifacts)

    saved = 0
    skipped = 0
    added_paths: List[Path] = []

    for p in paths:
        p = Path(p)
        if not p.exists() or p.suffix.lower() != ".pdf":
            continue

        sha = sha256_file(p)
        if is_known(reg, sha):
            skipped += 1
            continue

        target = raw / f"{p.stem}-{sha[:8]}.pdf"
        shutil.copy2(p, target)

        meta = {
            "original_name": p.name,
            "saved_as": target.name,
            "sha256": sha,
            "ingested_at": int(time.time()),
        }
        register_doc(reg, sha, meta)
        added_paths.append(target)
        saved += 1

    # persist registry once
    save_registry(artifacts, reg)

    # rebuild topics ONCE for all docs (faster)
    stats = build_topics_for_docs(raw, artifacts)

    return {
        "saved": saved,
        "skipped": skipped,
        "added_paths": added_paths,
        "stats": stats,  # may contain n_docs, n_pages, n_topics
    }