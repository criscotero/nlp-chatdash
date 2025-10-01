import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Iterable

def ctfidf_keywords(grouped_texts: list[str], topn: int, stopwords: Iterable[str] | None = None):
    # Normalize input: list[str] with minimal content
    docs = [str(t or "").strip() for t in grouped_texts]
    docs = [t for t in docs if len(t) >= 3]  # drop empties/tiny fragments

    # sklearn>=1.7: stop_words must be 'english', a list or None (NOT a set)
    stop_list = None
    if stopwords is not None:
        stop_list = sorted({s.lower() for s in stopwords if isinstance(s, str)})

    if not docs:
        # Return empty “model” that won’t crash callers
        def top_terms(_row): return ""
        class _Dummy:
            def toarray(self): return np.zeros((1, 1))
        return _Dummy(), top_terms

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words=stop_list, min_df=1)
    try:
        X = vec.fit_transform(docs)
    except ValueError:
        # Empty vocabulary after stopwords → behave like no topics
        def top_terms(_row): return ""
        class _Dummy:
            def toarray(self): return np.zeros((1, 1))
        return _Dummy(), top_terms

    terms = vec.get_feature_names_out()

    def top_terms(row, _terms=terms):
        arr = row.toarray()[0]
        if arr.size == 0:
            return ""
        idx = np.argsort(arr)[::-1][:topn]
        return ", ".join(_terms[idx])

    return X, top_terms