# CV RAG

Small RAG project to ask questions about your CV. It runs retrieval locally and uses Groq for answer generation.

## Stack

- **Embeddings:** `BAAI/bge-small-en-v1.5` (local, via sentence-transformers)
- **Vector store:** ChromaDB, saved in `chroma_db/`
- **LLM:** Groq API (free tier)
- **Frontend:** Streamlit

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put your CV in `data/` (PDF, .txt or .md).

Create a `.env` file with your Groq key (get one at console.groq.com/keys):

```
GROQ_API_KEY=your_key_here
```

Without a key, `ask.py` and the app still run the retrieval steps, which is useful to see what the system finds.

## Run

```bash
python ingest.py                                          # steps 1-4: index the CV
python ask.py "Which backend technologies does Ahmed use?"  # steps 5-11 in the terminal
python ask.py "Where did he study?" --no-llm              # retrieval only
streamlit run app.py                                      # web interface
```

Re-run `python ingest.py` whenever you change your CV, `CHUNK_SIZE`, `CHUNK_OVERLAP` or `EMBED_MODEL`. Changing `TOP_K` or `LLM_MODEL` does not need a re-ingest.

## Project files

| File | Purpose |
|------|---------|
| `config.py` | All settings: paths, chunking, embedding model, top-k, LLM model |
| `ingest.py` | Indexing phase (steps 1-4) |
| `ask.py` | Query phase (steps 5-11), command-line |
| `app.py` | Streamlit chat interface, reuses the functions from `ask.py` |
| `list_models.py` | Lists the chat models available to your Groq key |

## Steps mapped to code

| Step | Where |
|------|-------|
| 1. Collect | `ingest.py` `load_documents` |
| 2. Chunk | `ingest.py` `chunk_text` |
| 3. Embed | `ingest.py` (SentenceTransformer) |
| 4. Store | `ingest.py` (ChromaDB) |
| 5-6. Query + embed | `ask.py` `retrieve` |
| 7. Retrieve top-k | `ask.py` `retrieve` |
| 8. Re-rank (optional) | not implemented, good next exercise |
| 9. Build prompt | `ask.py` `build_prompt` |
| 10. Generate | `ask.py` `generate` (Groq API) |
| 11. Cite | `ask.py` `main`, and the Sources dropdown in `app.py` |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `Collection [...] does not exist` | Run `python ingest.py` first |
| Chroma name validation error | Collection names need at least 3 characters (`COLLECTION` in `config.py`) |
| Groq `model_not_found` (404) | The model was retired. Run `python list_models.py` and set `LLM_MODEL` in `config.py` |
| Groq 429 | Rate limit on the free tier. Wait a minute and retry |
| Poor retrieval | Mention the person's name in the question, raise `TOP_K`, or lower `CHUNK_SIZE` |

## Things to experiment with

- Change `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K` in `config.py` and compare answers
- Ask something not in the CV and check it says "I don't know"
- Try another embedding model and compare which chunks are retrieved
- Add a re-ranker (e.g. a cross-encoder) as step 8

## Privacy

Your CV contains personal details. `.env`, `data/` and `chroma_db/` are in `.gitignore` and should never be committed. Chunks of your CV are sent to Groq when generating an answer.