from __future__ import annotations

# -----------------------------
# Standard library imports
# -----------------------------
import atexit
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# -----------------------------------------------
# Silence HF tokenizers fork warning (pre-import)
# -----------------------------------------------
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# -----------------------------
# Third-party imports
# -----------------------------
import gradio as gr
import numpy as np
import pandas as pd
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# -----------------------------
# Local application imports
# -----------------------------
from app.config import settings
from app.features.docs_index import add_documents, ensure_index, query
from app.pipeline.log_decorators import log_query
from app.pipeline.log_utils import bump, log_ingest_event, log_query_event
from app.pipeline.topics import build_topics_for_docs
from app.rag.infer import responder
from app.rag.train import build_faq_index
from app.utils.hash import sha256_file
from app.utils.text import norm
from app.rag.synthesis import synth_with_hits
from app.pipeline.initialize import initialize_corpus

# --------------------------------------------------------------------------------------
# Paths & model bootstrap
# --------------------------------------------------------------------------------------

DATA = settings.DATA_DIR
ARTI = settings.ARTIFACTS_DIR
DOCS_DIR = settings.DOCS_DIR
ARTI.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

FAQ_EMB = ARTI / "faq_q_embeddings.npy"
FAQ_QAS = ARTI / "faq_train_qas.parquet"
MODEL_FILE = ARTI / "rag_model_name.txt"

DOCS_IDX = ARTI / "docs_index.parquet"        # chunks indexed (doc, page, chunk_id, text)
DOCS_EMB = ARTI / "docs_embeddings.npy"       # embeddings of chunks

MODEL_NAME = MODEL_FILE.read_text().strip() if MODEL_FILE.exists() else settings.MODEL_NAME
_model = SentenceTransformer(MODEL_NAME)  # used only for Docs Q&A lightweight index


# --------------------------------------------------------------------------------------
# FAQ (RAG) wiring (uses your responder)
# --------------------------------------------------------------------------------------

from app.rag.infer import responder
from app.pipeline.log_decorators import log_query
from app.config import settings

@log_query(settings.ARTIFACTS_DIR, kind="faq")
def chat_faq_fn(
    message: str,
    history,                 # ChatInterface always passes this (unused is fine)
    tau: float,
    k: int,
    tau_conf: float,
    debug: bool,
):
    """
    ChatInterface handler that returns a dict:
      - role/content => ChatInterface UI
      - answer/mode/confidence/... => decorator logging
    """
    try:
        out = responder(message, tau=float(tau), k=int(k), debug=True)
        ans   = out.get("answer", "") or ""
        conf  = float(out.get("confidence", 0.0))
        refq  = out.get("ref_question", "")
        base_mode = str(out.get("mode", "")).lower()
        conf_ok = conf >= float(tau_conf)
        mode = "abstain" if (base_mode == "abstain" or not conf_ok ) else "answer"

        # Text shown in the chat UI
        conf_ok = conf >= float(tau_conf)
        effective_mode = "abstain" if (base_mode == "abstain" or not conf_ok) else "answer"

        # UI text
        if effective_mode == "answer":
            content = ans if ans else "Sin contenido de respuesta."
        else:
            content = "No hay suficiente confianza para responder."

        if debug:
            content = f"{ans}\n\n— conf: {conf:.3f} | ref: {refq}"

        # ✅ Return a DICT (not a tuple) so ChatInterface can render it
        #    and the decorator can still read 'answer' & 'mode' from the same dict
        return {
            "role": "assistant",
            "content": content,      # what the user sees
            "answer": ans,           # what the decorator reads
            "mode": mode,            # "answer" | "abstain"
            "confidence": conf,
            "threshold": float(tau_conf),
            "k": int(k),
            "ref_question": refq,
        }

    except FileNotFoundError:
        return {
            "role": "assistant",
            "content": ("FAQ index no encontrado. Ve a la pestaña **Admin**, "
                        "sube un CSV (question,answer) y pulsa **Train FAQ Index**."),
            "answer": "",
            "mode": "abstain",
            "missing": True,
        }
    except Exception as e:
        return {
            "role": "assistant",
            "content": f"ERROR: {e}",
            "answer": "",
            "mode": "abstain",
            "error": str(e),
        }
    
    
@log_query(settings.ARTIFACTS_DIR, kind="faq")
def faq_answer(query: str, tau: float = 0.35, k: int = 5, tau_conf: float = 0.35):
    out = responder(query, tau=float(tau), k=int(k), debug=True)
    conf = float(out.get("confidence", 0.0))
    mode = str(out.get("mode", "")).lower()
    if mode == "abstain" or conf < float(tau_conf):
        return ("No hay suficiente confianza para responder.",
                {"mode": "abstain", "confidence": conf, "threshold": float(tau_conf), "top_k": out.get("top_k", [])})
    return out.get("answer", "") or "", out

# --------------------------------------------------------------------------------------
# Docs Q&A: ingest + index + search
# --------------------------------------------------------------------------------------
def index_pdfs(files):
    """
    UI handler (tiny):
      - stage uploads into a temp folder
      - call initialize_corpus(folder)  => ingest + topics + index (saved on disk)
      - log + bump
    """
    # 0) collect uploads
    tmp_paths = [Path(f.name) for f in (files or []) if getattr(f, "name", None)]
    if not tmp_paths:
        bump(ARTI)
        return "No se recibieron PDFs."

    # 1) stage to a temp folder (so initializer can take a folder path)
    staging = ARTI / "_staging_uploads"
    staging.mkdir(parents=True, exist_ok=True)
    staged = []
    for p in tmp_paths:
        if p.exists() and p.suffix.lower() == ".pdf":
            dest = staging / p.name
            # copy (not move) to keep Gradio tmp intact
            dest.write_bytes(p.read_bytes())
            staged.append(dest)

    if not staged:
        bump(ARTI)
        return "No se encontraron PDFs válidos."

    # 2) initialize corpus from that folder (topics + index persisted)
    #    reindex="added" is fast; use "all" if you changed chunking/embeddings
    res = initialize_corpus(init_path=staging)

    # 3) logging (best-effort)
    added = [Path(x).name for x in res.get("added_paths", [])]
    for name in added:
        log_ingest_event(ARTI, doc=name, status="ingested")
    # duplicates aren't listed in added_paths; log uploads that didn't appear as 'ingested'
    uploaded_names = {p.name for p in staged}
    ingested_names = set(added)
    for name in sorted(uploaded_names - ingested_names):
        log_ingest_event(ARTI, doc=name, status="duplicate")

    # 4) bump dashboard watchers
    bump(ARTI)

    # 5) user message
    saved   = int(res.get("saved", 0))
    skipped = int(res.get("skipped", 0))
    stats   = res.get("stats", {}) or {}
    return (
        f"✅ Guardados {saved}, omitidos {skipped}. "
        f"Docs: {stats.get('n_docs', 0)} | Páginas: {stats.get('n_pages', 0)} | "
        f"Tópicos: {stats.get('n_topics', 0)}"
    )

@log_query(ARTI, kind="docs")  # we'll make the decorator handle abstention
def ask_docs(query_text: str, k: int = 5, tau: float = 0.35):
    """
    Returns (answer, hits). Shows hits even when top similarity < tau.
    Abstention will be decided/logged by the decorator.
    """
    answer, hits = query(query_text, _model, k=int(k))
    if not hits:
        return "No encontré contenido relevante.", []

    top_sim = float(hits[0].get("sim", 0.0))
    if top_sim < float(tau):
        # Keep evidences visible, but soften the answer text
        answer = f"No hay suficiente confianza (sim={top_sim:.2f} < τ={float(tau):.2f})."
        
        if use_chatgpt:
        # reemplaza el answer base por uno generado con GPT
            answer = synth_with_hits(query_text, hits, answer)

    return answer, hits
    
# --------------------------------------------------------------------------------------
# Streamlit dashboard (run app/dashboard/app.py)
# --------------------------------------------------------------------------------------
STREAMLIT_PORT = int(os.environ.get("STREAMLIT_PORT", "8510"))  # avoid 8501 clash
STREAMLIT_URL = f"http://localhost:{STREAMLIT_PORT}"
_streamlit_proc = None

def start_streamlit():
    global _streamlit_proc
    if _streamlit_proc is not None and _streamlit_proc.poll() is None:
        return
    
    env = {**os.environ, "PYTHONPATH": os.getcwd()}
    
    _streamlit_proc = subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", "app/dashboard/dashboard_app.py",
            "--server.port", str(STREAMLIT_PORT),
            "--server.headless", "true",
            "--server.enableCORS", "false",
            "--server.enableXsrfProtection", "false",
        ],
        env=env,
    )
    time.sleep(1.5)

def stop_streamlit():
    global _streamlit_proc
    if _streamlit_proc and _streamlit_proc.poll() is None:
        _streamlit_proc.terminate()

atexit.register(stop_streamlit)
start_streamlit()

def open_dashboard_link():
    return f"[Open Dashboard]({STREAMLIT_URL}) — asegúrate de que el dashboard está ejecutándose."

def train_from_csv(csv_file):
    """
    Concatena el CSV recibido con data/faqs_train.csv (si existe),
    guarda el resultado en el mismo dst y vuelve a entrenar el índice FAQ.
    """
    if csv_file is None:
        return "Sube un CSV con columnas: question,answer"

    data_dir = getattr(settings, "DATA_DIR", Path("data"))
    dst = data_dir / "faqs_train.csv"
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Leemos el nuevo archivo
        src_path = Path(getattr(csv_file, "name", csv_file))
        df_new = pd.read_csv(src_path)

        # Si ya existe un CSV previo, lo leemos
        if dst.exists():
            df_old = pd.read_csv(dst)
            df_all = pd.concat([df_old, df_new], ignore_index=True)
        else:
            df_all = df_new

        # Guardamos concatenado (sin dedupe, tal como pediste)
        df_all.to_csv(dst, index=False)

        # Reentrenamos
        build_faq_index(dst)
        bump(settings.ARTIFACTS_DIR)

        return (
            f"✅ Entrenamiento completado. Guardado en {dst}\n"
            f"Total de filas ahora: {len(df_all)}"
        )

    except Exception as e:
        return f"❌ Falló el entrenamiento: {e}"




# --- One router for the 3 modes ---
def unified_chat_fn(
    message: str,
    history,              
    use_faq: bool,
    use_docs: bool,
    use_chatgpt: bool,    
    tau: float,
    k: int,
    tau_conf: float,
    debug: bool,
):
   
    # 1) FAQ only
    if (use_faq and not use_docs) or (not use_faq and not use_docs):
        # Reuse your existing FAQ chat (decorated, returns the proper dict)
        return chat_faq_fn(message, history, tau, k, tau_conf, debug)

    # 2) DOCS only
    if use_docs and not use_chatgpt:
        ans, doc_hits = ask_docs(message, k=int(k), tau=float(tau))  
        
        return {
            "role": "assistant",
            "content": ans,
            "answer": ans,
            "mode": "answer" if doc_hits else "abstain",
            "hits": doc_hits,
        }

    # 3) DOCS + ChatGPT (synthesis on top of hits)
    if use_docs and use_chatgpt:
        ans, doc_hits = ask_docs(message, k=int(k), tau=float(tau))  
        synth = synth_with_hits(message, doc_hits, ans)
        return {
            "role": "assistant",
            "content": synth,
            "answer": synth,   
            "mode": "answer" if doc_hits else "abstain",
            "hits": doc_hits,
        }
        
        
# --------------------------------------------------------------------------------------
# Gradio UI
# --------------------------------------------------------------------------------------
with gr.Blocks(title="AI Support Suite") as demo:
    gr.Markdown("# 🤖 AI Support Suite\n- **FAQ Chat (RAG)**\n- **Docs Q&A (RAG PDFs)**\n- **Subir PDFs e indexar**\n- **Dashboard**")

    # --- FAQ as ChatInterface ---
    with gr.Tab("FAQ Chat"):
        gr.Markdown("Chatea con el índice de **FAQs**. Ajusta τ (búsqueda), Top-K y el umbral de abstención si lo necesitas.")
        tau = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Tau de búsqueda (FAQ)")
        topk = gr.Slider(1, 10, value=5, step=1, label="Top-K evidencias")
        tau_conf = gr.Slider(0.0, 1.0, value=0.30, step=0.01, label="Umbral de confianza para abstenerse")
        debug = gr.Checkbox(value=False, label="Mostrar info de depuración (conf/ref)")

        gr.ChatInterface(
            fn=chat_faq_fn,                   
            type="messages",
            additional_inputs=[tau, topk, tau_conf, debug],
            title="RAG FAQ",
            description="Haz una pregunta. El bot recupera respuestas del índice de FAQs; se abstiene si la confianza < umbral.",
    )
        # --- FAQ Top-K (non-chat) ---
        gr.Markdown("---\n### 🔎 Buscar en FAQs (Top-K sin chat)")
        q = gr.Textbox(label="Tu pregunta (FAQ)",
                    lines=3,          
                    max_lines=6,      
                    placeholder="En que te podemos ayudar...")
        tau = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Tau de búsqueda (similaridad)")
        k = gr.Slider(1, 10, value=5, step=1, label="Top-K evidencias")
        tau_conf = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Umbral de confianza para abstenerse")
        btn = gr.Button("Responder")
        ans = gr.Textbox(label="Respuesta",
                    lines=3,          
                    max_lines=6,      
                    placeholder="Respuesta...")
        info = gr.JSON(label="Debug (confidence, mode, top-k)")
        btn.click(faq_answer, inputs=[q, tau, k, tau_conf], outputs=[ans, info])

    # --- Docs Q&A ---
    with gr.Tab("Docs Q&A (RAG PDFs)"):
        
        kk  = gr.Slider(1, 10, value=5, step=1, label="Top-K chunks")
        tau = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Umbral de similitud (τ)")
        qq = gr.Textbox(
            label="Tu pregunta sobre documentos",
            lines=3,          
            max_lines=6,      
            placeholder="Escribe aquí tu pregunta..."
            
            )
        ask_btn = gr.Button("Buscar en documentos")
        ans_docs = gr.Textbox(label="Respuesta",
                    lines=3,          
                    max_lines=6,      
                    placeholder="Respuesta..."
        )
        hits = gr.JSON(label="Evidencias (chunks recuperados)")
        ask_btn.click(ask_docs, inputs=[qq, kk, tau], outputs=[ans_docs, hits])
        
    # --- Upload PDFs + Rebuild ---
    with gr.Tab("Subir PDFs"):
        up = gr.File(label="Carga uno o varios PDFs", file_count="multiple", file_types=[".pdf"])
        go = gr.Button("Guardar + Recalcular Tópicos + Indexar")
        status = gr.Textbox(label="Estado")
        go.click(index_pdfs, inputs=[up], outputs=[status])
        
       # --- Unified Chat ---
    with gr.Tab("CHAT: FAQs + DOCs + ChatGPT"):
        gr.Markdown("Chatea con el índice de **FAQs**. Ajusta τ (búsqueda), Top-K y el umbral de abstención si lo necesitas.")
        with gr.Row():
            use_faq     = gr.Checkbox(value=True,  label="Usar FAQ")
            use_docs    = gr.Checkbox(value=False, label="Usar Documentos (RAG)")
            use_chatgpt = gr.Checkbox(value=False, label="Usar ChatGPT con Documentos")
        tau = gr.Slider(0.0, 1.0, value=0.35, step=0.01, label="Tau de búsqueda (FAQ)")
        topk = gr.Slider(1, 10, value=5, step=1, label="Top-K evidencias")
        tau_conf = gr.Slider(0.0, 1.0, value=0.70, step=0.01, label="Umbral de confianza para abstenerse")
        debug = gr.Checkbox(value=False, label="Mostrar info de depuración (conf/ref)")

        gr.ChatInterface(
            fn=unified_chat_fn,                 
            type="messages",
            additional_inputs=[use_faq, use_docs, use_chatgpt, tau, topk, tau_conf, debug],
            title="Chat (FAQ / RAG / RAG+ChatGPT)",
            description="Haz una pregunta. Marca las casillas para elegir el modo. FAQ = índice de preguntas; Documentos = PDFs; ChatGPT+Docs = síntesis con contexto.",
    )

    # --- Dashboard (embedded + link) ---
    with gr.Tab("Dashboard"):
        gr.Markdown("### Streamlit Dashboard (embedded)")
        link_btn = gr.Button("Open Dashboard Link")
        dash_out = gr.Markdown()
        link_btn.click(fn=open_dashboard_link, outputs=dash_out)
        gr.HTML(f'<iframe src="{STREAMLIT_URL}" style="width:100%; height:80vh; border:none;"></iframe>')

    # --- Admin: Train FAQ from CSV ---
    with gr.Tab("Admin"):
        gr.Markdown("### Retrain FAQ Index (CSV con columnas: question,answer)")
        csv = gr.File(label="Sube faqs_train.csv", file_types=[".csv"])
        train_btn = gr.Button("Train FAQ Index")
        train_out = gr.Textbox(label="Training status")
        train_btn.click(fn=train_from_csv, inputs=csv, outputs=train_out)

if __name__ == "__main__":
    demo.launch()