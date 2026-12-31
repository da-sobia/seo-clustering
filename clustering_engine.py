"""TF-IDF embeddings, cluster selection, clustering and PCA projection."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

# intent and filler words would otherwise dominate the topical clusters
STOP = list(ENGLISH_STOP_WORDS | {"best", "buy", "review", "guide", "price", "deals", "discount",
                                  "comparison", "choose", "beginners", "online", "near", "2026"})


def vectorize(queries):
    vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), sublinear_tf=True)
    tfidf = vec.fit_transform(queries)
    k = min(50, min(tfidf.shape) - 1)
    dense = normalize(TruncatedSVD(k, random_state=0).fit_transform(tfidf))  # LSA embedding
    return dense, tfidf, vec.get_feature_names_out()


def search_k(X, k_range=range(2, 26)) -> pd.DataFrame:
    rows = []
    distinct = len(np.unique(X.round(8), axis=0))  # identical queries cannot be split
    for k in k_range:
        if k >= min(distinct + 1, len(X)):
            break
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def run(df: pd.DataFrame, k: int | None = None, method: str = "kmeans"):
    if len(df) < 4:
        raise ValueError("need at least four queries")
    X, tfidf, terms = vectorize(df["query"].fillna("").astype(str))
    scores = search_k(X)
    k = k or int(scores.loc[scores.silhouette.idxmax(), "k"])
    model = (KMeans(k, n_init=10, random_state=0) if method == "kmeans" else AgglomerativeClustering(k))
    out = df.copy()
    out["cluster"] = model.fit_predict(X)
    out[["x", "y"]] = PCA(2, random_state=0).fit_transform(X)
    labels = {}
    for c in sorted(out.cluster.unique()):
        weight = tfidf[(out.cluster == c).to_numpy()].mean(axis=0).A1
        labels[c] = ", ".join(terms[i] for i in weight.argsort()[::-1][:3])
    out["cluster_label"] = out.cluster.map(labels)
    return out, scores, float(silhouette_score(X, out.cluster)) if out.cluster.nunique() > 1 else 0.0


def summarise(out: pd.DataFrame) -> pd.DataFrame:
    s = out.groupby(["cluster", "cluster_label"]).agg(
        keywords=("query", "count"), total_volume=("search_volume", "sum"),
        avg_competition=("competition", "mean")).reset_index()
    s["opportunity"] = s.total_volume * (1 - s.avg_competition)
    return s.sort_values("opportunity", ascending=False)
