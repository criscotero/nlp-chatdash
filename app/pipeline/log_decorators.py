# app/pipeline/log_decorators.py
from __future__ import annotations
from functools import wraps
import time
from pathlib import Path
from app.pipeline.log_utils import log_query_event, bump
from typing import List, Dict, Optional
import json

def log_query(
    artifacts_dir: Path,
    kind: str,                             # "faq" | "docs"
    *,
    min_sim: float | None = None,          # threshold for docs abstention (0..1)
    min_conf: float | None = None          # threshold for faq abstention (0..1)
):
    """
    Decorator that:
      - measures latency
      - parses the returned value:
          FAQ: str | (str, dict) | dict
          Docs: (str, list[dict]) | (str, {"hits": [...]})
      - decides mode ("answer"/"abstain") using hits (docs) or confidence (faq)
      - logs via log_query_event and touches .bump
      - returns EXACTLY the original result
    """
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.time()
            result = fn(*args, **kwargs)
            latency_ms = int((time.time() - t0) * 1000)

            # ---------- Common parse ----------
            answer: str = ""
            hits: List[Dict[str, Any]] = []
            answered: bool = False         # only for FAQ branch
            meta: Dict[str, Any] = {}

            if isinstance(result, tuple) and len(result) >= 2:
                answer = result[0] if isinstance(result[0], str) else str(result[0])
                second = result[1]
                if kind == "docs":
                    if isinstance(second, list):
                        hits = second
                    elif isinstance(second, dict):
                        hits = second.get("hits", []) or []
                else:  # FAQ
                    if isinstance(second, dict):
                        meta = second
                        mode = str(meta.get("mode", "")).lower()
                        answered = (mode == "answer") or bool(meta.get("answered", False))
                    else:
                        answered = bool(answer.strip())
            elif isinstance(result, str):
                answer = result
                if kind == "faq":
                    answered = bool(answer.strip())
                # docs single string is unusual; treat as no hits
            elif isinstance(result, dict):
                # FAQ sometimes returns a dict with "answer", etc.
                answer = str(result.get("answer", ""))
                if kind == "faq":
                    mode = str(result.get("mode", "")).lower()
                    meta = result
                    answered = (mode == "answer")
            else:
                answer = str(result)

            # ---------- Branch: DOCS ----------
            if kind == "docs":
                top_sim: Optional[float] = None
                doc: Optional[str] = None
                chunk_id: Optional[int] = None
                sources: List[str] = []

                if hits:
                    top = hits[0] or {}
                    # similarity
                    s = top.get("sim", None)
                    try:
                        top_sim = float(s) if s is not None else None
                    except Exception:
                        top_sim = None
                    # source formatting
                    doc = top.get("doc")
                    cid = top.get("chunk_id")
                    try:
                        chunk_id = int(cid) if cid is not None else None
                    except Exception:
                        chunk_id = None
                    if doc is not None and chunk_id is not None:
                        sources = [f"{doc}#chunk{chunk_id}"]

                # Decide abstention:
                thr = float(min_sim) if min_sim is not None else 0.0
                mode = "answer" if (top_sim is not None and top_sim >= thr) else "abstain"
                has_source = bool(sources)

                log_query_event(
                    artifacts_dir,
                    answer=answer or "",
                    mode=mode,
                    latency_ms=latency_ms,
                    sources=sources,
                    has_source=has_source,
                    doc=doc,
                    chunk_id=chunk_id,
                    top_sim=top_sim,
                    threshold=thr,
                )
                bump(artifacts_dir)
                return result

            # ---------- Branch: FAQ ----------
            # Prefer explicit responder mode; otherwise use confidence/answer
            confidence: Optional[float] = None
            if "confidence" in meta:
                try:
                    confidence = float(meta["confidence"])
                except Exception:
                    confidence = None

            responder_mode = str(meta.get("mode", "")).lower() if meta else ""
            thr_conf = float(min_conf) if min_conf is not None else 0.0

            if responder_mode in ("answer", "abstain"):
                mode = responder_mode
            else:
                mode = "answer"
                if (not answer.strip()) or (confidence is not None and confidence < thr_conf):
                    mode = "abstain"

            log_query_event(
                artifacts_dir,
                answer=answer or "",
                mode=mode,
                latency_ms=latency_ms,
                sources=(["FAQ"] if mode == "answer" else []),
                has_source=False,          # flip to True if you later attach sources for FAQ
                confidence=confidence,
                threshold=thr_conf,
            )
            bump(artifacts_dir)
            return result

        return wrapper
    return deco