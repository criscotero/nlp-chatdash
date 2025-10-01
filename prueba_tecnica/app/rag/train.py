# app/rag/train.py
import numpy as np, pandas as pd
from pathlib import Path
from app.config import settings
from app.utils.text import norm
from app.features.embeddings import load_model, embed_texts

def build_faq_index(train_csv: Path = settings.DATA_DIR / "faqs_train.csv"):
    df = pd.read_csv(train_csv)
    assert {"question","answer"}.issubset(df.columns)
    df["question_n"] = df["question"].map(norm)
    df["answer_n"]   = df["answer"].map(norm)
    model = load_model()
    q_emb = embed_texts(df["question_n"].tolist(), model=model).astype("float32")
    art = settings.ARTIFACTS_DIR; art.mkdir(parents=True, exist_ok=True)
    np.save(art / "faq_q_embeddings.npy", q_emb)
    df[["question","answer","question_n","answer_n"]].to_parquet(art / "faq_train_qas.parquet", index=False)
    (art / "rag_model_name.txt").write_text(settings.MODEL_NAME)