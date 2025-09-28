# app/pipeline/log_utils.py
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
import time
import json

def _now_ms() -> int:
    return int(time.time() * 1000)

def _append_parquet_row(path: Path, row: dict):
    df = pd.DataFrame([row])
    if path.exists():
        old = pd.read_parquet(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_parquet(path, index=False)

def append_jsonl(artifacts_dir: Path, filename: str, row: dict) -> None:
    """
    Append a single row (dict) as JSON to a .jsonl file inside artifacts_dir.
    Creates the file if it doesn't exist.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fpath = artifacts_dir / filename
    with fpath.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def bump(artifacts_dir: Path):
    (artifacts_dir / ".bump").write_text(str(time.time()))


def log_query_event(
    artifacts_dir: Path,
    *,
    answer: str,
    mode: str,                       # "answer" | "abstain" | ...
    latency_ms: Optional[int],
    sources: Optional[list[str]] = None,
    doc: Optional[str] = None,
    chunk_id: Optional[int] = None,
    **extra: Any,                    # accepts confidence, threshold, top_sim, query, etc.
) -> None:
    """
    Append a single usage log row. Accepts arbitrary extra fields via **extra.
    - sources are stored as JSON text for parquet compatibility.
    - has_source is derived unless explicitly provided in extra.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    usage_path = artifacts_dir / "usage_logs.parquet"

    # Normalize fields
    src_list = list(sources) if isinstance(sources, list) else []
    has_source = bool(extra.get("has_source", bool(src_list)))

    row: Dict[str, Any] = {
        "ts_ms": _now_ms(),
        "event": "query",
        "mode": str(mode),
        "answer": str(answer) if answer is not None else "",
        "latency_ms": int(latency_ms) if latency_ms is not None else None,
        "doc": doc,
        "chunk_id": int(chunk_id) if chunk_id is not None else None,
        "has_source": has_source,
        # Store sources as JSON string for parquet safety
        "sources_json": json.dumps(src_list, ensure_ascii=False),
    }

    # Merge any additional metadata (confidence, threshold, top_sim, query, etc.)
    for k, v in extra.items():
        # avoid clobbering the normalized fields above unless you intend to
        if k not in row:
            row[k] = v

    _append_parquet_row(usage_path, row)
    bump(artifacts_dir)



def log_ingest_event(
    artifacts_dir: Path,
    *,
    doc: Optional[str] = None,
    status: Optional[str] = None,
    sha256: Optional[str] = None,
    saved_as: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> None:
    """
    Registra eventos de ingesta. Firma tolerante a versiones previas.
    Puedes pasar doc/status/sha256/saved_as y cualquier otro campo vía kwargs.
    """
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    row: Dict[str, Any] = {
        "ts": int(time.time() * 1000),
        "event": "ingest",
        "doc": doc,
        "status": status,
        "sha256": sha256,
        "saved_as": saved_as,
    }
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k not in row or row[k] is None:
                row[k] = v
    for k, v in kwargs.items():
        if k not in row or row[k] is None:
            row[k] = v
    append_jsonl(artifacts_dir, "ingest_logs.jsonl", row)