from pathlib import Path
from pypdf import PdfReader, errors as pypdf_errors
from app.utils.text import clean
def read_pdf_pages(path: Path):
    pages = []
    try:
        r = PdfReader(str(path))
    except (pypdf_errors.PdfReadError, OSError):
        return pages
    if getattr(r, "is_encrypted", False):
        try: r.decrypt("")
        except Exception: return pages
    for i, p in enumerate(r.pages):
        try: txt = p.extract_text() or ""
        except Exception: txt = ""
        pages.append({"doc": path.name, "page": i+1, "text": txt, "text_clean": clean(txt)})
    return pages
def read_pdf_full(path: Path) -> str:
    try:
        r = PdfReader(str(path))
    except (pypdf_errors.PdfReadError, OSError):
        return ""
    if getattr(r, "is_encrypted", False):
        try: r.decrypt("")
        except Exception: return ""
    texts = []
    for p in r.pages:
        try: texts.append(p.extract_text() or "")
        except Exception: texts.append("")
    return clean("\n".join(texts))
