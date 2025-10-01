# app/pipeline/log_decorators.py
from __future__ import annotations
from functools import wraps
import time
from pathlib import Path
from app.pipeline.log_utils import log_query_event, bump

def log_query(artifacts_dir: Path, kind: str):  # kind: "faq" | "docs"
    """
    Decorador que:
      - mide latencia,
      - intenta inferir 'answered' (FAQ) o 'hits' (Docs) del valor devuelto por la función,
      - escribe usage_logs.parquet y toca .bump,
      - y devuelve EXACTAMENTE lo que devolvió la función original (sin cambiar la firma).

    Formatos de retorno soportados:
      FAQ:
        - str
        - (str, dict) donde dict puede contener 'mode'=='answer' o 'answered': True/False
      Docs:
        - (str, list[dict])  # típicamente (answer, hits)
        - (str, dict) con {'hits': list[dict]}
    """
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.time()
            result = fn(*args, **kwargs)
            latency_ms = int((time.time() - t0) * 1000)

            # ------------------------------------------------
            # Parseo genérico de salida para logging
            # ------------------------------------------------
            answer = None
            answered = False
            hits = []
            sources = []

            # Normalizar distintos retornos:
            # 1) Tuplas
            if isinstance(result, tuple) and len(result) >= 2:
                answer = result[0]
                second = result[1]

                if kind == "docs":
                    if isinstance(second, list):
                        hits = second
                    elif isinstance(second, dict):
                        hits = second.get("hits", [])
                    else:
                        hits = []
                else: 
                    if isinstance(second, dict):
                        mode = str(second.get("mode", "")).lower()
                        answered = (mode == "answer") or bool(second.get("answered", False))
                    else:
                        answered = True if isinstance(answer, str) and answer.strip() else False

            # 2) String plano
            elif isinstance(result, str):
                answer = result
                if kind == "faq":
                    answered = True if answer.strip() else False
                else:
                    hits = []

            # 3) Cualquier otra cosa: intenta algo razonable
            else:
                # Si es dict tipo out (FAQ return_debug)
                if isinstance(result, dict):
                    answer = result.get("answer", "")
                    mode = str(result.get("mode", "")).lower()
                    answered = (mode == "answer")
                else:
                    answer = str(result)

            # ------------------------------------------------
            # Construir data para log_query_event
            # ------------------------------------------------
            if kind == "docs":
                mode = "answer" if hits else "abstain"
                if hits:
                    top = hits[0]
                    doc = top.get("doc")
                    chunk_id = top.get("chunk_id")
                    sources = [f"{doc}#chunk{chunk_id}"] if doc is not None and chunk_id is not None else []
                    log_query_event(
                        artifacts_dir,
                        answer=answer,
                        mode=mode,
                        latency_ms=latency_ms,
                        sources=sources,
                        doc=doc,
                        chunk_id=int(chunk_id) if isinstance(chunk_id, int) or (isinstance(chunk_id, str) and chunk_id.isdigit()) else None,
                    )
                else:
                    log_query_event(
                        artifacts_dir,
                        answer=answer,
                        mode=mode,
                        latency_ms=latency_ms,
                        sources=[],
                    )
            else:  # kind == "faq"
                mode = "answer" if answered else "abstain"
                sources = ["FAQ"] if answered else []
                log_query_event(
                    artifacts_dir,
                    answer=answer,
                    mode=mode,
                    latency_ms=latency_ms,
                    sources=sources,
                )

            bump(artifacts_dir)
            return result  

        return wrapper
    return deco