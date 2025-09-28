# app/features/docs_index.py
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from typing import Iterable
from app.config import settings
from app.io.pdf_reader import read_pdf_full
from app.utils.text import norm

ARTI = settings.ARTIFACTS_DIR
DOCS_IDX = ARTI / "docs_index.parquet"
DOCS_EMB = ARTI / "docs_embeddings.npy"

def _simple_chunk(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    text = (text or "").replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    if not text:
        return [""]
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + max_chars])
        i += max_chars - overlap
    return out

def ensure_index() -> tuple[pd.DataFrame, np.ndarray]:
    ARTI.mkdir(parents=True, exist_ok=True)
    if DOCS_IDX.exists() and DOCS_EMB.exists():
        return pd.read_parquet(DOCS_IDX), np.load(DOCS_EMB)
    df = pd.DataFrame(columns=["doc","page","chunk_id","text"])
    df.to_parquet(DOCS_IDX, index=False)
    np.save(DOCS_EMB, np.zeros((0, 384), dtype="float32"))  # 384 para MiniLM
    return df, np.load(DOCS_EMB)

def add_documents(paths: Iterable[Path], model) -> tuple[pd.DataFrame, np.ndarray]:
    idx, X = ensure_index()
    new_rows, new_vecs = [], []
    for p in paths:
        full = read_pdf_full(p)
        chunks = _simple_chunk(full, max_chars=800, overlap=100)
        for j, ch in enumerate(chunks):
            new_rows.append({"doc": p.name, "page": 0, "chunk_id": j, "text": ch})
            v = model.encode([norm(ch)], normalize_embeddings=True, show_progress_bar=False).astype("float32")[0]
            new_vecs.append(v)
    if new_rows:
        add_df = pd.DataFrame(new_rows)
        idx = pd.concat([idx, add_df], ignore_index=True)
        X = np.vstack([X, np.vstack(new_vecs)]) if X.size else np.vstack(new_vecs)
        idx.to_parquet(DOCS_IDX, index=False)
        np.save(DOCS_EMB, X)
    return idx, X

def query(query: str, model, k: int = 5) -> tuple[str, list[dict]]:
    idx, X = ensure_index()
    if idx.empty or X.size == 0:
        return "No hay documentos indexados.", []
    qv = model.encode([norm(query)], normalize_embeddings=True, show_progress_bar=False).astype("float32")[0]
    sims = (qv @ X.T).ravel()
    top = np.argsort(-sims)[:k]
    hits = []
    for i in top:
        row = idx.iloc[int(i)]
        s = float(sims[int(i)])
        txt = row["text"]
        hits.append({"doc": row["doc"], "chunk_id": int(row["chunk_id"]), "sim": s, "text": (txt[:500] + ("..." if len(txt)>500 else ""))})
    ans = hits[0]["text"] if hits else "No encontré contenido relevante."
    return ans, hits