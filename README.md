# SEO and digital content keyword clustering engine

Groups search queries by topic to plan content. Data, volumes and competition scores are synthetic.

## Method
1. **TF-IDF** weights terms common in a query but rare overall. Intent words such as "buy" and "guide" are removed so clusters form around topics.
2. **Embedding:** truncated SVD (latent semantic analysis). This captures word co-occurrence, not true synonyms; a sentence-embedding model would do better.
3. **Cluster count:** inertia (elbow) and silhouette, s = (b - a) / max(a, b). The app picks the best silhouette and shows both curves.
4. **K-Means or agglomerative** clustering, then PCA to two dimensions for plotting only.

The demo gives 648 queries, 21 clusters and a silhouette of about 0.55 (K-Means). Templated data is easier to cluster than real search logs.

## Marketing use
Plan one pillar page per theme and supporting pages per cluster. `opportunity = volume x (1 - competition)` is a simple heuristic for ordering work. Check real search results for intent before writing.

## Setup
Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
Run from this folder.

```bash
python generate_keywords.py
streamlit run app.py
```

## Repository structure
```
generate_keywords.py   clustering_engine.py   app.py   requirements.txt   README.md
```
