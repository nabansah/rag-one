# Implementation Plan: Multi-Document QA with Hybrid Search + Re-ranking

## Context

`.claude/specs/spec.md` defines a learning project: a RAG pipeline that combines BM25 keyword search and Chroma vector search via Reciprocal Rank Fusion (RRF), re-ranks with a cross-encoder, and answers questions with citations through a Streamlit UI. The repo is currently a clean slate — an empty `main.py`, a `requirements.txt` that doesn't match the spec's stack, and no `.env`/`.gitignore`/`src`/`docs`/`ui` structure exist yet.

This plan translates the spec's 6 phases into a concrete build sequence with exact file paths, corrected dependencies, and decisions already resolved with the user. **This is a planning artifact only** — developers on the team will pick it up and implement it; nothing in this plan should be executed yet. PDF selection is intentionally left open for whoever implements Phase 0.

## Decisions Already Made

- **UI:** Streamlit (per spec's own recommendation).
- **Re-ranker:** local `sentence-transformers` cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), not Cohere Rerank API.
- **Python version:** recreate the venv on **Python 3.11 or 3.12** before any other work — do not attempt Python 3.14.3 (current venv). 3.14 is too new; `torch` (pulled in by `sentence-transformers`) and `chromadb` (depends on `onnxruntime`/`hnswlib`) have a high risk of missing wheels, which would stall Phase 0/4 mid-stream.
- **LLM/embeddings:** use `gpt-4o-mini` (or `gpt-4.1-mini`) + `text-embedding-3-small` instead of the spec snippet's `gpt-3.5-turbo`, which OpenAI is deprecating.
- **QA chain style:** custom procedural function in `src/qa_chain.py` (retrieve → rerank → build cited context → `ChatOpenAI.invoke`) instead of the spec's `RetrievalQA.from_chain_type` snippet — `RetrievalQA` is a deprecated LangChain abstraction and doesn't compose cleanly with a reranking step spliced between retrieval and generation.
- **Vector store integration:** use the dedicated `langchain-chroma` package, not the deprecated `langchain_community.vectorstores.Chroma` path from the spec snippet.
- **PDF documents:** left open — whoever picks up Phase 0 selects and sources the actual 3-5 PDFs (research papers / 10-Ks / tech docs) and documents the rationale in `docs/DATA_CHOICE.md`.

## File/Folder Structure

```
rag-one/
├── .env.example               # tracked, placeholder keys
├── .gitignore                 # new
├── requirements.txt           # corrected (see below)
├── README.md
├── main.py                    # repurpose as CLI entry point calling qa_chain
├── inspect_chunks.py
├── compare_retrievers.py
├── test_hybrid_retriever.py
├── full_pipeline.py
├── src/
│   ├── __init__.py
│   ├── config.py              # paths, model names, dotenv loading — single source of truth
│   ├── chunking.py
│   ├── retrievers.py
│   ├── hybrid_retriever.py
│   ├── reranker.py
│   └── qa_chain.py
├── ui/
│   └── app.py
├── data/
│   ├── pdfs/                  # source PDFs
│   └── chunks/                # persisted chunked Documents (chunks.pkl)
├── chroma_db/                 # Chroma persistent dir — gitignored, regenerable
├── logs/
├── outputs/
│   ├── sample_chunks.json
│   ├── retriever_comparison.txt
│   ├── hybrid_comparison.txt
│   └── reranking_analysis.txt
└── docs/
    ├── DATA_CHOICE.md
    ├── CHUNKING_STRATEGY.md
    ├── RETRIEVER_ANALYSIS.md
    ├── RRF_DESIGN.md
    ├── RERANKING_IMPACT.md
    ├── RUNNING_THE_DEMO.md
    └── DESIGN_DECISIONS.md
```

`src/config.py` is the one addition beyond the spec's literal layout: it centralizes `BASE_DIR`, `PDF_DIR`, `CHUNK_DIR`, `CHROMA_PERSIST_DIR`, `LOG_DIR`, `OUTPUT_DIR`, `EMBEDDING_MODEL`, `CHAT_MODEL`, `RERANKER_MODEL`, and `.env` loading — avoids hardcoding paths/model names across 7+ standalone scripts.

`data/chunks/chunks.pkl` matters because Chroma persists its own index but `BM25Retriever.from_documents()` rebuilds in-memory from raw documents on every run — it needs one canonical, persisted chunk set to stay in sync with the vector index.

## Phase 0 — Setup & Data Choice

1. Recreate the venv on Python 3.11 or 3.12 (replace the current 3.14.3 venv). Document the chosen interpreter in `README.md` prerequisites.
2. Write the corrected `requirements.txt`:
   - **Keep:** `langchain`, `langchain-core`, `langchain-community`, `langchain-openai`, `openai`, `python-dotenv`, `numpy`
   - **Remove:** `langchain-anthropic`, `langchain-google-genai`, `google-generativeai`, `langchain-huggingface`, `transformers`, `huggingface-hub`, `scikit-learn` (not part of this stack; `transformers` comes in transitively via `sentence-transformers`)
   - **Add:** `chromadb`, `langchain-chroma`, `rank-bm25`, `sentence-transformers`, `pydantic`, `pypdf`, `streamlit`
   - Run `pip install -r requirements.txt`, confirm clean install.
3. Create folder skeleton: `src/`, `ui/`, `data/pdfs/`, `data/chunks/`, `logs/`, `outputs/`, `docs/` (with `__init__.py` in `src/`, `.gitkeep` in empty dirs).
4. Create `.gitignore`:
   ```
   venv/
   .env
   __pycache__/
   *.pyc
   chroma_db/
   .ipynb_checkpoints/
   *.egg-info/
   logs/*.log
   ```
   Keep `outputs/*.json` and `outputs/*.txt` tracked — the spec wants these committed as discussion artifacts. Decide separately whether `data/pdfs/*.pdf` is committed or gitignored (binary size / licensing) and note the choice in `docs/DATA_CHOICE.md`.
5. Create `.env.example`:
   ```
   OPENAI_API_KEY=
   CHROMA_PERSIST_DIR=./chroma_db
   LOG_LEVEL=INFO
   ```
6. Select 3-5 PDFs (open item — see Decisions), place in `data/pdfs/`, write `docs/DATA_CHOICE.md`.
7. Add `src/config.py`.
8. Verify: OpenAI API key works (test embedding call), Chroma persistent client initializes.

## Phase 1 — Chunking

1. `src/chunking.py`: `load_pdfs(pdf_dir)` via `PyPDFLoader` (preserves `source`/`page` metadata); `chunk_documents(docs, chunk_size, chunk_overlap)` via `RecursiveCharacterTextSplitter`, adding `chunk_index`; `save_chunks`/`load_chunks` to/from `data/chunks/chunks.pkl`.
2. Experiment with `chunk_size` ∈ [256, 512, 1024] × `chunk_overlap` ∈ [0, 64, 128] interactively; only commit the final chosen parameters and reasoning (not every combination's output).
3. `inspect_chunks.py`: loads one PDF, chunks with final parameters, prints first 10 chunks + metadata, writes `outputs/sample_chunks.json`.
4. Run chunking across all selected PDFs, persist combined list to `data/chunks/chunks.pkl` — canonical input for Phases 2-4.
5. `docs/CHUNKING_STRATEGY.md` — justify chosen parameters against the actual selected PDFs.

## Phase 2 — Parallel BM25 + Vector Retrievers

1. `src/retrievers.py`:
   - `build_vector_retriever(chunks, persist_directory, k=10)`: use `langchain_chroma.Chroma.from_documents` + `OpenAIEmbeddings(model="text-embedding-3-small")` only if the persist directory is empty; otherwise reload via `Chroma(persist_directory=..., embedding_function=...)` to avoid re-embedding (and re-paying for) the same chunks every run.
   - `build_bm25_retriever(chunks, k=10)`: `BM25Retriever.from_documents(chunks)` loaded from `data/chunks/chunks.pkl`.
2. `compare_retrievers.py`: 5-10 test queries spanning exact-term, paraphrased, and mixed cases (wording depends on the chosen PDFs). Use `vectorstore.similarity_search_with_score(query, k=10)` directly (not `.as_retriever()`, which doesn't surface scores) to print BM25 vs. vector results side by side. Write `outputs/retriever_comparison.txt`.
3. `docs/RETRIEVER_ANALYSIS.md`.

## Phase 3 — RRF Hybrid Fusion

1. `src/hybrid_retriever.py`: implement `reciprocal_rank_fusion()` manually, generalized to accept N ranked lists. **Deviate from the spec's literal snippet**: dedupe by a composite key `(source, page, chunk_index)`, not `doc.page_content` alone — content-only dedup can collide across different chunks with similar/identical text from different sources.
2. `test_hybrid_retriever.py`: same test queries from Phase 2 through the hybrid retriever; print which underlying retriever "won" each fused position. Write `outputs/hybrid_comparison.txt`.
3. `docs/RRF_DESIGN.md`.

## Phase 4 — Re-ranking + LLM QA Chain

1. `src/reranker.py`: load `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` once as a module-level singleton (expensive to load repeatedly); `rerank_results(query, documents, reranker, top_k=5)`.
2. `src/qa_chain.py`: custom function `answer_question(query)` → hybrid retrieve k=15 → rerank to top_k=5 → build cited context → `ChatOpenAI(model="gpt-4o-mini").invoke(...)` → return answer + sources.
3. `full_pipeline.py`: end-to-end query → hybrid retrieval → rerank → QA, logging before/after rerank order to `outputs/reranking_analysis.txt`, printing citations (source + page).
4. `docs/RERANKING_IMPACT.md`.

## Phase 5 — UI + Documentation

1. `ui/app.py` (Streamlit): load the persisted Chroma index, persisted chunks (for BM25), and the cross-encoder model once via `@st.cache_resource` — not on every interaction. Text input → run `answer_question()` → display answer + sources.
2. `README.md`: architecture, hybrid search rationale, RRF explanation, cross-encoder rationale, design choices, per-phase observations, run instructions.
3. `docs/RUNNING_THE_DEMO.md`, `docs/DESIGN_DECISIONS.md` (rolls up choices from Phases 0-4).
4. Repurpose `main.py` as a CLI entry point (simple REPL calling `answer_question()`), complementing the Streamlit UI.
5. Manual test pass: 5-10 questions covering different retrieval scenarios; verify citations are accurate.

## Verification (per phase, once implemented)

- **Phase 0:** `pip install -r requirements.txt` succeeds on Python 3.11/3.12; test embedding call succeeds; Chroma persistent dir created.
- **Phase 1:** `python inspect_chunks.py` runs without errors; `outputs/sample_chunks.json` shows clean chunk boundaries with metadata.
- **Phase 2:** `python compare_retrievers.py` runs without crashing; output shows BM25 and vector results diverging on at least the exact-term and paraphrased test queries.
- **Phase 3:** `python test_hybrid_retriever.py` shows fused results drawing from both BM25 and vector sources, not all from one method.
- **Phase 4:** `python full_pipeline.py "<test question>"` returns an answer with accurate page/source citations; reranking log shows position changes.
- **Phase 5:** `streamlit run ui/app.py` launches; manual run-through of 5-10 questions returns correct citations end-to-end.
