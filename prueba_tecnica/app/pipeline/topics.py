# app/pipeline/topics_pipeline.py
from pathlib import Path
import pandas as pd, numpy as np
from app.config import settings
from app.io.pdf_reader import read_pdf_pages
from app.features.embeddings import embed_texts, load_model
from app.features.clustering import cluster_embeddings
from app.features.topics import ctfidf_keywords
import nltk
from nltk.corpus import stopwords

# cache to avoid re-downloading on every import
_STOPWORDS: set[str] | None = None

def _get_stopwords() -> list[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        # download only if missing, and be quiet
        nltk.download("stopwords", quiet=True)
        sw_es = stopwords.words("spanish")
        sw_en = stopwords.words("english")
        _STOPWORDS = list(set(sw_es) | set(sw_en))
    return _STOPWORDS

def build_topics_artifacts(docs_dir: Path | None = None, artifacts_dir: Path | None = None):
    docs_dir = docs_dir or settings.DOCS_DIR
    artifacts_dir = artifacts_dir or settings.ARTIFACTS_DIR
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # ---- Read pages
    rows = []
    for pdf in sorted(Path(docs_dir).glob("*.pdf")):
        rows.extend(read_pdf_pages(pdf))
    pages_df = pd.DataFrame(rows, columns=["doc", "page", "text", "text_clean"])

    # ---- Early exit: no text
    if pages_df.empty or pages_df["text_clean"].fillna("").astype(str).str.len().sum() == 0:
        (artifacts_dir / "topics_global_embeddings.csv").write_text("topic_id,top_keywords\n", encoding="utf-8")
        (artifacts_dir / "topics_per_doc_embeddings.csv").write_text("doc,topic_id,rank,weight,top_keywords\n", encoding="utf-8")
        (artifacts_dir / "pages_with_clusters.csv").write_text("doc,page,text,text_clean,cluster\n", encoding="utf-8")
        return {"n_docs": 0, "n_pages": 0, "n_topics": 0}

    # ---- Clean empties
    pages_df = pages_df[pages_df["text_clean"].astype(str).str.len() > 0].reset_index(drop=True)
    if pages_df.empty:
        (artifacts_dir / "topics_global_embeddings.csv").write_text("topic_id,top_keywords\n", encoding="utf-8")
        (artifacts_dir / "topics_per_doc_embeddings.csv").write_text("doc,topic_id,rank,weight,top_keywords\n", encoding="utf-8")
        (artifacts_dir / "pages_with_clusters.csv").write_text("doc,page,text,text_clean,cluster\n", encoding="utf-8")
        return {"n_docs": 0, "n_pages": 0, "n_topics": 0}

    # ---- Embeddings
    model = load_model()
    emb = embed_texts(pages_df["text_clean"].astype(str).tolist(), model=model, normalize=True)

    # ---- Clustering (your signature requires k)
    n = len(pages_df)
    k = min(3, max(1, n))  # 1..3 fallback
    labels = cluster_embeddings(emb, k=k, random_state=settings.RANDOM_STATE)
    pages_df["cluster"] = labels

    # ---- Remove HDBSCAN noise if present
    valid_mask = pages_df["cluster"] != -1 if (pages_df["cluster"] == -1).any() else slice(None)

    # ---- Concatenate text per cluster
    grouped = (
        pages_df[valid_mask]
        .groupby("cluster")["text_clean"]
        .apply(lambda s: " ".join(map(str, s)))
        .sort_index()
    )

    # Drop near-empty clusters (prevents empty vocabulary)
    grouped = grouped[grouped.map(lambda t: isinstance(t, str) and len(t.strip()) >= 3)]

    # ---- Early exit if no usable clusters
    if len(grouped) == 0:
        (artifacts_dir / "topics_global_embeddings.csv").write_text("topic_id,top_keywords\n", encoding="utf-8")
        (artifacts_dir / "topics_per_doc_embeddings.csv").write_text("doc,topic_id,rank,weight,top_keywords\n", encoding="utf-8")
        pages_df.to_csv(artifacts_dir / "pages_with_clusters.csv", index=False)
        return {
            "n_docs": int(pages_df["doc"].nunique()),
            "n_pages": int(len(pages_df)),
            "n_topics": 0,
        }

    # ---- c-TF-IDF
    stopwords= _get_stopwords()  
    X, top_terms = ctfidf_keywords(
        grouped.values.tolist(),
        topn=settings.TOPN_KEYWORDS,
        stopwords=stopwords
    )

    topics_global = pd.DataFrame(
        [{"topic_id": int(cid), "top_keywords": top_terms(X[i])} for i, cid in enumerate(grouped.index)]
    ).sort_values("topic_id")

    # ---- Map topics to docs
    doc_topics = (
        pages_df[valid_mask]
        .groupby(["doc", "cluster"]).size()
        .reset_index(name="count")
        .rename(columns={"cluster": "topic_id"})
    )
    doc_topics["rank"] = doc_topics.groupby("doc")["count"].rank(method="first", ascending=False)
    doc_topics = (
        doc_topics.sort_values(["doc", "rank"])
        .merge(topics_global, on="topic_id", how="left")
    )
    doc_topics["weight"] = doc_topics["count"] / doc_topics.groupby("doc")["count"].transform("sum")

    # ---- Persist
    topics_global.to_csv(artifacts_dir / "topics_global_embeddings.csv", index=False)
    doc_topics[["doc", "topic_id", "rank", "weight", "top_keywords"]].to_csv(
        artifacts_dir / "topics_per_doc_embeddings.csv", index=False
    )
    pages_df.to_csv(artifacts_dir / "pages_with_clusters.csv", index=False)

    summary = (
        doc_topics.query("rank <= 2")
        .groupby("doc")["top_keywords"]
        .apply(lambda xs: " | ".join(xs))
        .reset_index()
    )
    summary.to_csv(artifacts_dir / "topics_business_summary_embeddings.csv", index=False)

    return {
        "n_docs": int(pages_df["doc"].nunique()),
        "n_pages": int(len(pages_df)),
        "n_topics": int(topics_global["topic_id"].nunique()),
    }
    
    # app/pipeline/topics.py

def build_topics_for_docs(docs_dir: Path | None = None, artifacts_dir: Path | None = None):
    """
    Backwards-compatible wrapper.
    Delegates to build_topics_artifacts to avoid breaking imports that expect
    `build_topics_for_docs`.
    """
    return build_topics_artifacts(docs_dir=docs_dir, artifacts_dir=artifacts_dir)