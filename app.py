from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from clustering_engine import run, summarise
from generate_keywords import generate

st.set_page_config(page_title="Keyword clusters", layout="wide")
st.title("SEO keyword clustering")
file = st.sidebar.file_uploader("CSV with query, search_volume, competition", type="csv")
if file:
    df = pd.read_csv(file)
else:
    df = pd.read_csv("search_queries.csv") if Path("search_queries.csv").exists() else generate()
missing = {"query", "search_volume", "competition"} - set(df.columns)
if missing:
    st.error(f"Add these columns to the file: {sorted(missing)}")
    st.stop()
method = st.sidebar.selectbox("Method", ["kmeans", "agglomerative"])
auto = st.sidebar.checkbox("Choose cluster count automatically", True)
k = None if auto else st.sidebar.slider("Clusters", 2, 15, 6)


@st.cache_data
def cached(df, k, method):
    return run(df, k, method)


try:
    out, scores, quality = cached(df, k, method)
except ValueError as exc:
    st.error(f"Could not cluster: {exc}")
    st.stop()
st.metric("Silhouette score", f"{quality:.3f}")
st.plotly_chart(px.scatter(out, x="x", y="y", color="cluster_label", hover_name="query",
                           hover_data=["search_volume", "competition"]))
st.dataframe(summarise(out), hide_index=True)
a, b = st.columns(2)
a.plotly_chart(px.line(scores, x="k", y="inertia", title="Elbow"))
b.plotly_chart(px.line(scores, x="k", y="silhouette", title="Silhouette"))
export = out.drop(columns=["x", "y"]).sort_values(["cluster", "search_volume"], ascending=[True, False])
st.download_button("Download grouped keywords", export.to_csv(index=False), "keyword_clusters.csv")
