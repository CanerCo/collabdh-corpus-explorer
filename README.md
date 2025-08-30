# CollabDH: Interactive Corpus Explorer

An explainable, human-in-the-loop corpus search prototype for Digital Humanities.  
Shows matched terms and simple per-term contributions, supports lightweight user feedback that adapts ranking during a session, and logs interactions for later analysis.

## Features
- BM25 ranking over small public-domain German text samples
- Matched-term highlighting and context snippets
- Per-term hit counts as a simple contribution proxy
- Session-level feedback that reweights query terms
- Basic corpus coverage stats (by author, length)
- Minimal setup; no GPU or external services

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Place `.txt` files into the `data/` folder. File names of the form `author_title.txt` will be parsed into metadata automatically.

## How it works
- **Tokenization:** simple regex-based tokenizer for German.
- **Ranking:** `rank-bm25` over tokenized documents.
- **Explainability surface:** bold matched query terms and show per-term hit counts; this is a transparent, first-step signal.
- **Adaptation:** up- and downvotes scale in-session term weights to influence ranking for the current session.
- **Logging:** feedback is written as JSON Lines to `logs/interactions.jsonl`.

## Roadmap
- Metadata filters (author, year)
- Side-by-side comparison of ranking methods (TF‑IDF, embeddings)
- Export and replay of search sessions
- Small relevance-labeled evaluation set

## License
MIT
