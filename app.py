import json
import re
import time
from pathlib import Path
from collections import Counter, defaultdict

import streamlit as st
import pandas as pd
from rank_bm25 import BM25Okapi

DATA_DIR = Path("data")
LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def tokenize(text: str):
    """Very simple tokenizer suitable for German text."""
    return re.findall(r"[A-Za-zÄÖÜäöüß]+", text.lower())


def load_corpus():
    """Load .txt files from the data directory and return tokenized docs and a metadata dataframe."""
    docs, meta = [], []
    for p in sorted(DATA_DIR.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore")
        tokens = tokenize(text)
        docs.append(tokens)
        # derive naive author/title from filename: author_title.txt
        if "_" in p.stem:
            author, title = p.stem.split("_", 1)
        else:
            author, title = ("unknown", p.stem)
        meta.append({"id": p.name, "author": author, "title": title, "len_tokens": len(tokens)})
    return docs, pd.DataFrame(meta)


@st.cache_resource
def build_index():
    docs, meta = load_corpus()
    if not docs:
        # Build a tiny index to keep the app usable when empty
        docs = [["leer"]]
        meta = pd.DataFrame([{"id": "no_documents.txt", "author": "—", "title": "No documents found", "len_tokens": 1}])
    bm25 = BM25Okapi(docs)
    return bm25, docs, meta


def expand_query_tokens(q_tokens, weights):
    """Duplicate terms according to session weights for a simple reweighting effect."""
    expanded = []
    for t in q_tokens:
        w = max(1.0, float(weights.get(t, 1.0)))
        expanded += [t] * int(round(w))
    return expanded


def highlight(text, terms):
    """Bold matched terms (markdown)."""
    if not terms:
        return text
    pattern = r"(" + "|".join(re.escape(t) for t in terms if t) + r")"
    return re.sub(pattern, r"**\1**", text, flags=re.IGNORECASE)


def snippet_from_tokens(tokens, query_terms, window=40):
    """Return a small window around the first match, or the beginning if nothing matches."""
    indices = [i for i, tok in enumerate(tokens) if tok in query_terms]
    if not indices:
        preview = " ".join(tokens[:window])
        return preview + (" ..." if len(tokens) > window else "")
    i = indices[0]
    start = max(0, i - window // 2)
    end = min(len(tokens), start + window)
    return " ".join(tokens[start:end])


def log_event(event):
    event["ts"] = time.time()
    with open(LOG_DIR / "interactions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


st.set_page_config(page_title="CollabDH Corpus Explorer", layout="wide")
st.title("CollabDH: Interactive Corpus Explorer")

bm25, docs, meta = build_index()

if "term_weights" not in st.session_state:
    st.session_state.term_weights = defaultdict(lambda: 1.0)

query = st.text_input("Query", placeholder="z. B. liebe, krieg, natur")
k = st.slider("Results", 1, 20, 5)

col1, col2 = st.columns([3, 1])
with col2:
    st.markdown("**Term weights (session)**")
    if st.session_state.term_weights:
        wdf = pd.DataFrame(sorted(st.session_state.term_weights.items()), columns=["term", "weight"])
        st.dataframe(wdf, use_container_width=True, hide_index=True)
    if st.button("Reset term weights"):
        st.session_state.term_weights = defaultdict(lambda: 1.0)

if query:
    q_tokens = tokenize(query)
    q_expanded = expand_query_tokens(q_tokens, st.session_state.term_weights)
    scores = bm25.get_scores(q_expanded)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    results = []
    for i in top_idx:
        row = meta.iloc[i].to_dict()
        row["score"] = float(scores[i])
        toks = docs[i]
        snippet = snippet_from_tokens(toks, set(q_tokens))
        row["snippet"] = highlight(snippet, q_tokens)
        # simple per-term hit counts as "contribution" proxy
        hit_counts = Counter(t for t in toks if t in q_tokens)
        row["term_hits"] = dict(hit_counts)
        results.append(row)

    with col1:
        for r in results:
            st.markdown(f"**{r['title']}** · {r['author']} · {r['id']}  \nScore: {r['score']:.3f}")
            st.write(r["snippet"])
            if r["term_hits"]:
                terms_text = ", ".join(f"{t}×{c}" for t, c in r["term_hits"].items())
            else:
                terms_text = "—"
            st.caption(f"Matched terms: {terms_text}")
            c1, c2 = st.columns(2)
            if c1.button("Relevant", key=f"rel-{r['id']}"):
                for t in q_tokens:
                    st.session_state.term_weights[t] *= 1.2
                log_event({"event": "feedback", "id": r["id"], "label": 1, "query": query})
            if c2.button("Not relevant", key=f"nrel-{r['id']}"):
                for t in q_tokens:
                    st.session_state.term_weights[t] *= 0.9
                log_event({"event": "feedback", "id": r["id"], "label": 0, "query": query})

with st.expander("Corpus coverage"):
    st.write(meta.groupby("author").size().rename("docs").reset_index())
    st.write(meta[["author", "title", "len_tokens"]].sort_values("len_tokens", ascending=False).head(10))
    st.caption("Descriptive stats to understand which authors dominate the corpus.")
