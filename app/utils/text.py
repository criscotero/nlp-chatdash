import re, unicodedata
def clean(s: str) -> str:
    s = (s or "").lower()
    return re.sub(r"\s+", " ", s).strip()

def norm(s: str) -> str:
    s = str(s).strip().lower()
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())