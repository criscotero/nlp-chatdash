import numpy as np
from sklearn.cluster import KMeans
def cluster_embeddings(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    return km.fit_predict(X)
