# BGR Mini RAG 📂

## Short tagline
Lightweight RAG demo — ingest a PDF, create embeddings, and query with an LLM. Clear, minimal, and built for learning and collaboration.

## Purpose
Build a compact, well-documented project that demonstrates what I’m learning and implementing in my day-to-day work applied on one of my hobbies (Board Games) — serving both as personal documentation and a way to share knowledge with others.

## Why it exists
To document and share practical lessons from real work with LLMs and data pipelines — helping others understand the end-to-end process of building a simple RAG system.

## What this repo shows
A minimal, end-to-end Retrieval-Augmented Generation (RAG) pipeline designed for clarity, learning, and reuse:
- Ingest a PDF, clean it using regex and local LLM, split it into searchable chunks, create embeddings, and index them in a vector store.
- Query the index with an LLM to generate answers grounded in the original document.
- Keep the implementation intentionally small and well-commented so it’s easy to read, run, and extend.

## What this is not
A production-ready system. This project focuses on clarity, experimentation, and knowledge sharing rather than scaling, security, or deployment.

## Quick notes
- **Focus:** readability, small surface area, and teaching the end-to-end flow.
- **Use cases:** personal reference, demos, and team knowledge sharing.
- **Extensibility:** components (chunker, embedder, vector store, or LLM) can be swapped easily without major changes.

## What’s in this repository
- **`src/ingest.py`**: Ingests a file you choose (PDF or plain text), optionally preprocesses it (regex-based cleanup), optionally cleans with a local LLM, then chunks, embeds with `OllamaEmbeddings('nomic-embed-text')`, and builds a FAISS index on disk (`src/faiss_store/`).
- **`src/query.py`**: Loads the FAISS index, creates a retriever and applies a cross-encoder reranker (local, English) to re-rank candidates before passing top results to a `RetrievalQA` chain with `OllamaLLM('mistral-nemo:12b')`.

---

Optional processing is included if you don't have powerful hardware because small “mini” models can struggle with nuanced cleanup. For educational purposes, this project shows how to use regular expressions (regex) and a local LLM for data cleaning and normalization.

In a real-world scenario, it’s common to use a stronger reasoning model for data cleaning to ensure higher text quality while maintaining control and privacy over your data.


The file `rb-koto.txt` serves as an example of the improved data quality and text processing achieved using such reasoning models.

## Quickstart

### Requirements
- **Python**: 3.13+
- **Ollama**: local model runner (server must be running)
- **Python packages** (install explicitly as below):
  - `langchain`, `langchain_community`, `langchain-ollama`
  - `langchain-text-splitters`
  - `pypdf`
  - `faiss-cpu`
  - `sentence-transformers`  ← for local cross-encoder reranking

### Install
```bash
# create & activate virtual env (macOS/Linux)
python3.13 -m venv .venv
source .venv/bin/activate
python -V

# install deps
pip install -U pip
pip install langchain langchain_community langchain-ollama langchain-text-splitters pypdf faiss-cpu sentence-transformers
```

#### Notes on dependency installation
- If you prefer `pip install -r requirements.txt`, be aware it currently lacks `langchain-ollama` and `langchain-text-splitters`. Install those two separately or add them to `requirements.txt`.
- `pyproject.toml` lists the complete dependencies used by the project. If you're using a plain `pip`/venv workflow, you can ignore it and just run the commands above.

### Ollama setup
```bash
# install (macOS)
brew install ollama

# start the server (keep it running)
ollama serve

# pull required models
ollama pull nomic-embed-text
ollama pull mistral-nemo:12b
# optional: LLM cleaner used during ingestion (configurable in CLI)
ollama pull phi3:14b

Note: Ingestion cleaner and embedding models can be overridden via flags (see CLI usage) or by editing `src/query.py` for the query model.
```

---

## Ingest your data (PDF or text)
- You can ingest either a PDF or a plain text file and control preprocessing/cleaning via flags.
 - Input type is auto-detected by file extension if `--type` is omitted.

### Quick examples
- PDF with preprocessing, no LLM cleaning:
```bash
python src/ingest.py --input src/rb-koto.pdf --type pdf --no-llm
```

- PDF with preprocessing and LLM cleaning (default):
```bash
python src/ingest.py --input src/rb-koto.pdf --type pdf
```

- Plain text without any processing (raw):
```bash
python src/ingest.py --input src/rb-koto.txt --type text --no-pre --no-llm
```

- Plain text with light preprocessing, no LLM cleaning:
```bash
python src/ingest.py --input src/rb-koto.txt --type text --no-llm
```

- Try different models and chunking:
```bash
python src/ingest.py \
  --input src/rb-koto.txt --type text \
  --llm-model phi3:14b \
  --embed-model nomic-embed-text \
  --chunk-size 1000 --chunk-overlap 100
```

- Print-only (skip embedding/FAISS, just print cleaned text):
```bash
python src/ingest.py --input src/rb-koto.pdf --type pdf --print-only
```

### CLI flags
- `--input <path>`: file to ingest. Defaults to `src/rb-koto.pdf`.
- `--type {pdf,text}`: force input type (auto-detected by extension if omitted).
- `--no-pre`: disable preprocessing (headers/footers/bullets/whitespace joining, etc.).
- `--no-llm`: disable `llm_clean()` pass.
- `--llm-model <name>`: LLM used by cleaner (default `phi3:14b`).
- `--embed-model <name>`: embedding model (default `nomic-embed-text`).
- `--chunk-size`, `--chunk-overlap`: chunking parameters.
- `--print-only`: skip embedding/indexing and only print the final cleaned text.

- This will create/overwrite `src/faiss_store/` with the local FAISS index.

## Ask questions (RAG)
```bash
python src/query.py
```
- Loads `src/faiss_store/`, builds a retriever, applies a cross-encoder reranker, and queries with `mistral-nemo:12b`.
- Edit `question` in `src/query.py` to your needs.

### Reranking (local, optional but recommended)
- This project uses a local cross-encoder reranker to improve retrieval quality before answering.
- Implementation: `ContextualCompressionRetriever` + `CrossEncoderReranker` with `HuggingFaceCrossEncoder`.
- Default model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (English).

How it works (high level):
- **Retrieve k candidates** from FAISS (default `k=20`).
- **Rerank** them with the cross-encoder and keep **top_n** (default `top_n=5`).
- Feed those to the LLM for final answer generation.

Tune it in `src/query.py`:
- **Pre-rerank pool**: `search_kwargs={"k": 20}`
- **Post-rerank count**: `CrossEncoderReranker(..., top_n=5)`
- **Model choice**: change `cross-encoder/ms-marco-MiniLM-L-6-v2` to your preferred cross-encoder. For multilingual Spanish support try `BAAI/bge-reranker-v2-m3`.

  Notes:
  - First run will download the cross-encoder model; expect a short delay.
  - No changes to ingestion are required; reranking only affects query-time retrieval.

#### Trade-offs
- **Latency vs. quality**: reranking improves answer grounding but adds per-query compute. Keep `k` modest (15–50) and `top_n` small (3–7) to balance speed and quality.
- **Compute/memory**: cross-encoders run on CPU by default; a GPU speeds things up. Expect higher RAM usage than plain vector search.
- **Cold start**: first run downloads model weights; subsequent runs use cache.
- **Model fit**: use an English model (`ms-marco-MiniLM-L-6-v2`) for English content; switch to a multilingual reranker (e.g., `BAAI/bge-reranker-v2-m3`) for mixed languages.

---

## Customize
- **Query model**: change `OllamaLLM(model='mistral-nemo:12b')` in `src/query.py`.
- **Chunking**: tweak `--chunk-size` and `--chunk-overlap` flags in `src/ingest.py`.
- **Input selection**: pass `--input` and optionally `--type {pdf,text}` to `src/ingest.py`.
- **Cleaner behavior**: use `--no-llm` to disable or `--llm-model <name>` to change the cleaner model.

## Troubleshooting
- **Ollama not reachable**: ensure `ollama serve` is running and models are pulled.
- **Model too heavy**: try a lighter model (e.g., `mistral` or `phi3:mini`).
- **FAISS deserialization**: `allow_dangerous_deserialization=True` is used when loading; only load indexes you trust.
- **Python version**: the project targets Python 3.13 per `.python-version` and `pyproject.toml`.
- **Rebuild the index**: delete the `src/faiss_store/` directory and re-run ingestion.
- **Cleaning helpers**: `src/ingest.py` uses helpers defined in `src/text_cleaning.py` (e.g., `collapse_whitespace`, `llm_clean`, etc.). To bypass cleaning for quick tests, run with `--no-pre --no-llm`.

## Project structure
```
rb-llm/
├─ src/
│  ├─ ingest.py
│  ├─ query.py
│  ├─ rb-koto.pdf        # example PDF to ingest
│  ├─ rb-koto.txt        # example cleaned text for comparison/testing
│  └─ faiss_store/       # created after ingestion
├─ pyproject.toml
└─ README.md
```
