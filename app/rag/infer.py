# app/rag/infer.py
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from app.config import settings
from app.utils.text import norm
from app.features.embeddings import load_model

ART = settings.ARTIFACTS_DIR

_model = None
_train = None
_X = None

def _ensure_loaded():
    """Load model + artifacts on first use; be robust if files are missing."""
    global _model, _train, _X
    if _model is not None and _train is not None and _X is not None:
        return

    ART.mkdir(parents=True, exist_ok=True)

    # If rag_model_name.txt doesn't exist yet, fall back to settings.MODEL_NAME
    model_name_path = ART / "rag_model_name.txt"
    model_name = settings.MODEL_NAME
    if model_name_path.exists():
        model_name = model_name_path.read_text().strip()

    faq_parquet = ART / "faq_train_qas.parquet"
    faq_emb = ART / "faq_q_embeddings.npy"
    if not faq_parquet.exists() or not faq_emb.exists():
        raise FileNotFoundError(
            "RAG artifacts not found. Run `uv run python -m app.cli build-index` "
            "after placing data/faqs_train.csv with columns question,answer."
        )

    _model = load_model(model_name)
    _train = pd.read_parquet(faq_parquet)
    _X = np.load(faq_emb)

def _embed_q(q: str):
    _ensure_loaded()
    return _model.encode([norm(q)], normalize_embeddings=True, show_progress_bar=False).astype("float32")[0]

def retrieve(q: str, k: int = 5):
    _ensure_loaded()
    v = _embed_q(q)
    sims = _X @ v
    top = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in top]

def responder(q: str, tau: float | None = None, k: int = 5, debug: bool = False):
    _ensure_loaded()
    tau = settings.TAU if tau is None else tau
    top = retrieve(q, k=k)
    idx, conf = top[0]
    ans = _train.iloc[idx]["answer"]
    refq = _train.iloc[idx]["question"]
    mode = "answer" if conf >= tau else "abstain"
    if debug:
        ev = [{"ref_question": _train.iloc[i]["question"], "sim": float(s)} for i, s in top]
        return {"answer": ans, "confidence": conf, "ref_question": refq, "mode": mode, "topk": ev}
    return ans if conf >= tau else "No estoy completamente seguro. ¿Puedes reformular o consultar a soporte?"