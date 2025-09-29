# app/pipeline/init_corpus.py
from __future__ import annotations
from typing import Dict, Any, Optional, Sequence
from pathlib import Path
import numpy as np

from sentence_transformers import SentenceTransformer

from app.config import settings
from app.pipeline.ingest import ingest_many
from app.features.docs_index import add_documents  # idempotent builder/merger

ARTI = settings.ARTIFACTS_DIR
DOCS = settings.DOCS_DIR
DOCS_IDX = ARTI / "docs_index.parquet"
DOCS_EMB = ARTI / "docs_embeddings.npy"

def _save_index(idx_df, X) -> None:
    ARTI.mkdir(parents=True, exist_ok=True)
    if idx_df is not None and len(idx_df) > 0:
        idx_df.to_parquet(DOCS_IDX, index=False)
    if X is not None:
        np.save(DOCS_EMB, np.asarray(X, dtype="float32"))

def _index_all_docs() -> Dict[str, Any]:
    """(Re)build the lightweight docs index for ALL PDFs currently in DOCS_DIR and save it."""
    model = SentenceTransformer(settings.MODEL_NAME)
    all_pdfs = sorted(DOCS.glob("*.pdf"))
    idx_df, X = add_documents(all_pdfs, model)
    _save_index(idx_df, X)
    return {
        "n_chunks": 0 if idx_df is None else int(len(idx_df)),
        "index_paths": {"parquet": str(DOCS_IDX), "embeddings": str(DOCS_EMB)},
    }

def initialize_corpus(init_path: Path) -> Dict[str, Any]:
    """
    Initialize corpus end-to-end from a given folder:
      - Ingest all PDFs (dedup + registry + copy)
      - Rebuild topics ONCE
      - Build & save docs index for ALL docs in DOCS_DIR
    """
    init_path = Path(init_path)
    if not init_path.exists() or not init_path.is_dir():
        raise ValueError(f"Init path {init_path} is not a valid folder")

    pdfs = sorted(init_path.glob("*.pdf"))
    if not pdfs:
        return {"saved": 0, "skipped": 0, "added_paths": [], "stats": {}, "note": f"No PDFs found in {init_path}"}

    # 1) Ingest all
    res = ingest_many(pdfs)   # rebuilds topics too

    # 2) Build docs index for ALL docs
    all_pdfs = sorted(DOCS.glob("*.pdf"))
    model = SentenceTransformer(settings.MODEL_NAME)
    idx_df, X = add_documents(all_pdfs, model)
    _save_index(idx_df, X)

    return {
        **res,
        "index_paths": {"parquet": str(DOCS_IDX), "embeddings": str(DOCS_EMB)},
        "n_docs_indexed": len(idx_df) if idx_df is not None else 0,
    }