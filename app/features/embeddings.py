import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings
def load_model(name: str | None = None) -> SentenceTransformer:
    return SentenceTransformer(name or settings.MODEL_NAME)
def embed_texts(texts: list[str], model=None, normalize=True, batch_size=64):
    model = model or load_model()
    return model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=normalize)
