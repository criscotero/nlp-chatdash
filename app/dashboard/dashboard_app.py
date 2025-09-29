import pandas as pd
import streamlit as st
from pathlib import Path
import sys
from app.config import settings
import time
from streamlit_autorefresh import st_autorefresh 

ARTI = settings.ARTIFACTS_DIR
DATA = settings.DATA_DIR

WATCH_FILES = [
    ARTI / "docs_index.parquet",
    ARTI / "docs_registry.parquet",
    ARTI / "usage_logs.parquet",               # <-- se actualiza en cada consulta/ingesta
    ARTI / "rag_predictions.csv",
    ARTI / "rag_metrics.json",
    ARTI / "topics_business_summary_embeddings.csv",
    ARTI / "topics_per_doc_embeddings.csv",
    ARTI / "topics_global_embeddings.csv",
    ARTI / ".bump",                            # <-- “timbre” que toca el chat/ingesta
]

def _mtime_or_0(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except Exception:
        return 0.0

def artifacts_signature() -> str:
    """Firma basada en mtimes de artefactos. Cambia => invalida caché."""
    mtimes = [str(int(_mtime_or_0(p))) for p in WATCH_FILES]
    return "|".join(mtimes)

@st.cache_data(show_spinner=False)
def _read_parquet_cached(path: Path, sig: str):
    return pd.read_parquet(path) if path.exists() else None

@st.cache_data(show_spinner=False)
def _read_csv_cached(path: Path, sig: str):
    return pd.read_csv(path) if path.exists() else None

def read_parquet(path: Path):
    return _read_parquet_cached(path, artifacts_signature())

def read_csv(path: Path):
    return _read_csv_cached(path, artifacts_signature())

# Sidebar: autorefresh + botón manual
with st.sidebar:
    st.markdown("### ⏱️ Auto-refresh")
    auto = st.toggle("Actualizar automáticamente", value=True)
    interval = st.slider("Intervalo (seg)", 5, 60, 10)
    if st.button("🔄 Actualizar ahora"):
        st.cache_data.clear()
        st.rerun()

# Refresco por tiempo
if auto:
    st_autorefresh(interval=interval * 1000, key="auto_ref")

# Refresco por cambio de firma (archivos)
_sig = artifacts_signature()
if "last_sig" not in st.session_state:
    st.session_state["last_sig"] = _sig
elif st.session_state["last_sig"] != _sig:
    st.session_state["last_sig"] = _sig
    st.cache_data.clear()
    st.rerun()
# --- END WATCH ---

st.set_page_config(page_title="AI Docs & FAQ – Dashboard", layout="wide")
st.title("📊 AI Docs & FAQ – Dashboard")

rag_metrics_path = ARTI / "rag_metrics.json"     
# -----------------------------
# 🤖 FAQs – Métricas (solo FAQs)
# -----------------------------
st.header("🤖 FAQs – Métricas (solo FAQs)")

# --- Read FAQ eval metrics (rag_metrics.json) ---
faq_acc_all = faq_acc_any = faq_f1 = None
faq_n_test = faq_n_train = None
try:
    import json
    if (ARTI / "rag_metrics.json").exists():
        _m = json.loads(rag_metrics_path.read_text(encoding="utf-8"))
        faq_acc_all  = _m.get("accuracy_contains_all")
        faq_acc_any  = _m.get("accuracy_contains_any")   
        faq_f1       = _m.get("f1")                     
        faq_n_test   = _m.get("n_test")                 
        faq_n_train  = _m.get("n_train")                
except Exception as e:
    st.warning(f"No pude leer rag_metrics.json: {e}")

# --- Documents processed (count now, without waiting for later sections) ---
_docs_idx_path = ARTI / "docs_index.parquet"
_docs_reg_path = ARTI / "docs_registry.parquet"

docs_idx_now = read_parquet(_docs_idx_path)
docs_reg_now = read_parquet(_docs_reg_path)

n_docs_now = None
n_chunks_now = None
if docs_idx_now is not None and len(docs_idx_now) > 0:
    n_chunks_now = len(docs_idx_now)
    if "doc" in docs_idx_now.columns:
        n_docs_now = docs_idx_now["doc"].nunique()
elif docs_reg_now is not None and len(docs_reg_now) > 0:
    if "filename" in docs_reg_now.columns:
        n_docs_now = docs_reg_now["filename"].nunique()
    if "n_chunks" in docs_reg_now.columns:
        n_chunks_now = int(docs_reg_now["n_chunks"].fillna(0).sum())

# --- Render KPI cards ---
c1, c2, c3, c4, c5  = st.columns(5)
c1.metric("Accuracy (contains ALL)", value=f"{faq_acc_all:.1%}" if isinstance(faq_acc_all, (int, float)) else "—")
c2.metric("Accuracy (contains ANY)", value=f"{faq_acc_any:.1%}" if isinstance(faq_acc_any, (int, float)) else "—")
c3.metric("F1 Score",              f"{faq_f1:.3f}"      if isinstance(faq_f1, (int,float)) else "—")
c4.metric("Nº Preguntas test",         f"{int(faq_n_test):,}"   if isinstance(faq_n_test, (int,float)) else "—")
c5.metric("Nº Preguntas train",        f"{int(faq_n_train):,}"  if isinstance(faq_n_train, (int,float)) else "—")


if n_chunks_now is not None:
    st.caption(f"Chunks indexados: {n_chunks_now:,}")
else:
    st.caption("Chunks indexados: —")

# -----------------------------
# Helpers
# -----------------------------
def try_read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None

def try_read_parquet(path: Path):
    return pd.read_parquet(path) if path.exists() else None

def est_tokens_from_text_len(text_series: pd.Series, chars_per_token: float = 4.0) -> int:
    # Heurístico rápido: 1 token ~ 4 chars (depende del idioma/modelo)
    total_chars = text_series.fillna("").map(len).sum()
    return int(round(total_chars / chars_per_token))

# -----------------------------
# Fuentes de datos esperadas
# -----------------------------
# Documentos indexados
docs_idx_path = ARTI / "docs_index.parquet"            # columnas esperadas: [doc, page, chunk_id, text, ...]
docs_reg_path = ARTI / "docs_registry.parquet"         # opcional: catálogo de documentos

# Uso / Tiempos / Métricas de consultas
usage_path    = ARTI / "usage_logs.parquet"            # opcional: logs de uso (ver esquema sugerido abajo)

# Chatbot RAG
rag_preds_path   = ARTI / "rag_predictions.csv"        # opcional (columnas esperadas: [question, pred, pred_mode, pred_conf, has_source?])

# Tópicos
sum_path = ARTI / "topics_business_summary_embeddings.csv"
tpd_path = ARTI / "topics_per_doc_embeddings.csv"
tglobal_path = ARTI / "topics_global_embeddings.csv"

# -----------------------------
# KPIs de Documentos
# -----------------------------

st.subheader("📄 Documentos – KPIs (Documentos Cargados)")

docs_idx = read_parquet(docs_idx_path)
docs_reg = read_parquet(docs_reg_path)

n_docs = n_chunks = est_tokens = None

def _norm_name(x):
    try:
        return Path(str(x)).name.strip()
    except Exception:
        return str(x).strip()

# 1) Prefer registry (incluye PDFs sin chunks)
if docs_reg is not None and len(docs_reg) > 0:
    if "filename" in docs_reg.columns:
        names = (
            docs_reg["filename"]
            .astype(str).map(_norm_name)
            .replace({"", "nan", "None"}, pd.NA)
            .dropna()
            .unique()
        )
        n_docs = int(len(names))
    if "n_chunks" in docs_reg.columns:
        n_chunks = int(pd.to_numeric(docs_reg["n_chunks"], errors="coerce").fillna(0).sum())

# 2) Fallback/complement with index
if docs_idx is not None and len(docs_idx) > 0:
    if (n_docs is None or n_docs == 0) and "doc" in docs_idx.columns:
        names = (
            docs_idx["doc"]
            .astype(str).map(_norm_name)
            .replace({"", "nan", "None"}, pd.NA)
            .dropna()
            .unique()
        )
        n_docs = int(len(names))
    if n_chunks is None:
        n_chunks = int(len(docs_idx))
    if est_tokens is None and "text" in docs_idx.columns:
        est_tokens = est_tokens_from_text_len(docs_idx["text"])

# 3) Coalesce to zeros for display
if n_docs is None:
    n_docs = 0
if n_chunks is None:
    n_chunks = 0

# ---- KPIs ----
c1, c2, c3 = st.columns(3)
c1.metric("Documentos", value=f"{n_docs:,}")
c2.metric("Chunks indexados", value=f"{n_chunks:,}")
c3.metric("Tokens estimados", value=f"{est_tokens:,}" if est_tokens is not None else "—")

if docs_reg is None and docs_idx is None:
    st.info("No encontré docs_index.parquet ni docs_registry.parquet en artifacts. Sube e indexa PDFs para ver KPIs.")

# -----------------------------
# Top documentos más consultados
# -----------------------------
st.header("📈 KPIs de Uso")
st.subheader("Top documentos más consultados")

usage    = read_parquet(usage_path)
# Esquema sugerido para usage_logs.parquet:
# columns: ["ts","event","doc","chunk_id","latency_ms","ingest_time_ms","embed_time_ms","has_source","mode"]
# event ∈ {"ingest","embed","query"}
if usage is not None and "doc" in usage.columns:
    # Filtrar eventos de query (consultas del chat)
    usage_q = usage[usage.get("event", "").eq("query")] if "event" in usage.columns else usage
    top_docs = (usage_q.groupby("doc").size().reset_index(name="hits")
                .sort_values("hits", ascending=False).head(10))
    if len(top_docs) > 0:
        st.dataframe(top_docs)
    else:
        st.info("Sin consultas registradas aún.")
else:
    st.info("No encontré usage_logs.parquet con columna 'doc'. Si quieres este KPI, registra consultas en ese archivo.")

# -----------------------------
# Tiempos: ingesta, embedding, latencia
# -----------------------------
st.subheader("⏱️ Tiempos de proceso")

def safe_mean(s: pd.Series):
    if s is None:
        return None
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.mean()) if len(s) else None

avg_ingest_ms = avg_embed_ms = avg_query_ms = None

if usage is not None:
    if "ingest_time_ms" in usage.columns:
        avg_ingest_ms = safe_mean(usage["ingest_time_ms"])
    if "embed_time_ms" in usage.columns:
        avg_embed_ms = safe_mean(usage["embed_time_ms"])
    if "latency_ms" in usage.columns:
        avg_query_ms = safe_mean(usage["latency_ms"])

c4, c5, c6 = st.columns(3)
c4.metric("Ingesta (ms)", value=f"{avg_ingest_ms:.0f}" if avg_ingest_ms is not None else "—")
c5.metric("Embeddings (ms)", value=f"{avg_embed_ms:.0f}" if avg_embed_ms is not None else "—")
c6.metric("Latencia consulta (ms)", value=f"{avg_query_ms:.0f}" if avg_query_ms is not None else "—")

if usage is None:
    st.info("No hay usage_logs.parquet. Registra tiempos (ingest_time_ms, embed_time_ms, latency_ms) para ver esta sección.")

# -----------------------------
# Tasa de abstención y % con fuente
# -----------------------------
st.subheader("🤖 Calidad de respuestas")

abst_rate = None
pct_with_source = None

# 1) Si existe rag_predictions.csv (evaluación), úsalo:
rag_preds = read_csv(rag_preds_path)
if rag_preds is not None and len(rag_preds) > 0:
    if "pred_mode" in rag_preds.columns:
        abst_rate = (rag_preds["pred_mode"].astype(str) == "abstain").mean()
    # 'has_source' si lo guardas en eval (o puedes inferirlo si incluyes columnas de evidencia)
    if "has_source" in rag_preds.columns:
        pct_with_source = rag_preds["has_source"].mean()

# 2) Si no, intenta leer de usage_logs.parquet (runtime):
if (abst_rate is None or pct_with_source is None) and usage is not None:
    if abst_rate is None and "mode" in usage.columns:
        abst_rate = (usage["mode"].astype(str) == "abstain").mean()
    if pct_with_source is None and "has_source" in usage.columns:
        pct_with_source = usage["has_source"].astype(bool).mean()

c7, c8 = st.columns(2)
c7.metric("Tasa de abstención", value=f"{abst_rate:.1%}" if abst_rate is not None else "—")
c8.metric("% respuestas con fuente", value=f"{pct_with_source:.1%}" if pct_with_source is not None else "—")

if abst_rate is None and pct_with_source is None:
    st.info("Para estas métricas, registra 'pred_mode' en rag_predictions.csv o 'mode / has_source' en usage_logs.parquet.")

# -----------------------------
# Tópicos (tu sección original)
# -----------------------------
st.header("🧩 Tópicos detectados (Embeddings + c-TF-IDF)")

if sum_path.exists():
    st.subheader("Resumen ejecutivo (por documento)")
    summary = pd.read_csv(sum_path)
    st.dataframe(summary)
else:
    st.info("Ejecuta el pipeline para generar topics_business_summary_embeddings.csv")

if tpd_path.exists():
    st.subheader("Top tópicos por documento")
    tpd = pd.read_csv(tpd_path)
    st.dataframe(tpd.head(50))
    st.subheader("Peso agregado por tópico")
    agg = tpd.groupby("topic_id")["weight"].sum().reset_index().sort_values("weight", ascending=False)
    st.bar_chart(agg.set_index("topic_id"))
else:
    st.info("Falta topics_per_doc_embeddings.csv")

if tglobal_path.exists():
    st.subheader("Tópicos globales y keywords")
    tg = pd.read_csv(tglobal_path)
    st.dataframe(tg)
else:
    st.info("Falta topics_global_embeddings.csv")

# Debug opcional
st.caption(f"ARTIFACTS_DIR: {ARTI}")