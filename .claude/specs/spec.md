# Multi-Document QA with Hybrid Search + Re-ranking

## Project Overview

Build an advanced document question-answering system that combines multiple retrieval and ranking techniques to improve answer quality and precision. The system will ingest dense documents (PDFs), implement parallel BM25 keyword and vector search, merge results using reciprocal rank fusion, and re-rank candidates with a cross-encoder before passing to an LLM.

**Primary Goal:** Understand and implement the full retrieval pipeline that addresses the weaknesses of single-method retrieval systems, improving both recall and precision.

---

## Key Learning Objectives

1. **Chunking Strategies** — Learn why chunk size and overlap matter, test different approaches (fixed-size, recursive, semantic), and make informed trade-offs based on document characteristics
2. **Hybrid Retrieval** — Understand when and why combining keyword search (BM25) with semantic search (vector embeddings) catches what each method misses
3. **Reciprocal Rank Fusion (RRF)** — Implement principled score normalization across heterogeneous retrieval methods without needing to tune weights
4. **Cross-Encoder Re-ranking** — Learn why re-ranking improves precision, and how cross-encoders differ from bi-encoders in their computational model
5. **Observability & Testing** — Build testing habits: introspect at each phase (print chunks, compare retriever outputs, measure re-ranking impact)
6. **Production Considerations** — Package the pipeline for demo and discussion: UI, citations, reproducibility

---

## Technology Stack

- **LLM & Embeddings:** OpenAI (langchain_openai)
- **Vector Database:** Chroma (langchain_community.vectorstores)
- **Keyword Search:** rank_bm25
- **Retrieval Framework:** LangChain (EnsembleRetriever for RRF)
- **Re-ranking:** sentence-transformers (cross-encoder/ms-marco-MiniLM-L-6-v2) or Cohere Rerank API
- **UI:** Streamlit or Gradio
- **Document Processing:** PyPDF2 or pdfplumber

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ User Query                                                  │
└──────────────────────────┬──────────────────────────────────┘
                           │
                ┌──────────▼──────────┐
                │ Query Preprocessing │
                └──────────┬──────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
   ┌────▼────┐      ┌─────▼──────┐     ┌────▼────┐
   │ BM25    │      │   Vector   │     │  Hybrid │
   │Retriever│      │  Retriever │     │ Results │
   │         │      │  (Chroma)  │     │  (RRF)  │
   └────┬────┘      └─────┬──────┘     └────┬────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                 ┌────────▼────────┐
                 │   Re-ranker     │
                 │ (Cross-Encoder) │
                 └────────┬────────┘
                          │
                 ┌────────▼──────────┐
                 │  Top-K Results    │
                 │   (3-5 docs)      │
                 └────────┬──────────┘
                          │
                 ┌────────▼──────────┐
                 │   LLM Q&A Chain   │
                 └────────┬──────────┘
                          │
                 ┌────────▼──────────┐
                 │ Final Answer with │
                 │    Citations      │
                 └───────────────────┘
```

---

## Phase Breakdown

### Phase 0: Setup & Data Choice

**Objective:** Prepare development environment and select appropriate source documents that expose retrieval weaknesses.

**Tasks:**
1. Select 3-5 PDF documents with characteristics that will expose single-method retrieval limitations:
   - **Research papers** (arXiv) — dense with technical terms, specific numbers, citations
   - **Financial reports** (10-K filings) — specific metrics, dates, dollar amounts
   - **Technical documentation** — version numbers, API names, exact specifications
   - Avoid: generic articles, simple how-tos (won't expose gaps well enough for learning)

2. Set up Python environment:
   ```
   pip install langchain langchain-openai langchain-community chromadb rank-bm25
   pip install sentence-transformers pydantic
   pip install pypdf2 pdfplumber  # PDF processing
   pip install streamlit gradio   # UI (Phase 5)
   ```

3. Set up configuration:
   - Store OPENAI_API_KEY securely (.env file, added to .gitignore)
   - Create folder structure: `data/pdfs/`, `data/chunks/`, `logs/`, `outputs/`
   - Initialize Chroma vector store (persistent directory)

**Deliverables:**
- `data/pdfs/` folder with 3-5 selected PDFs
- `.env` file with OpenAI credentials (in .gitignore)
- `requirements.txt` with all dependencies
- Brief document description in `docs/DATA_CHOICE.md` explaining why each was selected

**Success Criteria:**
- ✅ Environment builds cleanly: `pip install -r requirements.txt` succeeds
- ✅ Can load and parse at least one PDF to text
- ✅ OpenAI API key verified working (test embedding call)
- ✅ Chroma persistent directory created

---

### Phase 1: Smarter Chunking

**Objective:** Develop and test chunking strategies that preserve context and idea boundaries, with metadata for source attribution.

**Key Concepts:**
- **Fixed-size chunking** — simple but may break mid-sentence
- **Recursive chunking** — LangChain's `RecursiveCharacterTextSplitter` tries semantic boundaries (newlines, paragraphs, sentences)
- **Semantic chunking** — advanced, breaks on topic shifts (not required; recursive is sufficient for learning here)

**Tasks:**
1. Implement document loading and parsing:
   ```python
   from langchain.document_loaders import PyPDFLoader
   # Load each PDF, preserving metadata: source filename, page number
   ```

2. Experiment with chunk parameters:
   - Test `chunk_size`: [256, 512, 1024]
   - Test `chunk_overlap`: [0, 64, 128]
   - For each combination, print first 5 chunks and visually inspect:
     - Does it break in the middle of sentences?
     - Does it preserve paragraph structure?
     - Is context preserved across chunks?

3. Settle on chunking strategy with justification:
   - Example: "chunk_size=1024, overlap=100 because our PDFs average 3-4 page chunks; smaller overlap would lose context in dense technical sections"
   - Document the rationale in code comments

4. Add rich metadata to each chunk:
   ```python
   chunk.metadata = {
       "source": "filename.pdf",
       "page": 3,
       "chunk_index": 5,
       "section": "Methods"  # optional, if extractable
   }
   ```

5. Create a test script (`inspect_chunks.py`) that:
   - Loads one PDF
   - Chunks it with your chosen parameters
   - Prints first 10 chunks with metadata
   - Saves sample chunks to `outputs/sample_chunks.json`

**Deliverables:**
- `src/chunking.py` — chunking logic with configurable parameters
- `inspect_chunks.py` — test script for chunk inspection
- `outputs/sample_chunks.json` — sample output showing first 10 chunks
- `docs/CHUNKING_STRATEGY.md` — justification for chunk_size and chunk_overlap choices

**Success Criteria:**
- ✅ All PDFs successfully chunked; no parsing errors
- ✅ Metadata (source, page) present on all chunks
- ✅ Print out confirms chunks don't break mid-sentence/idea (visual inspection)
- ✅ Can articulate why chosen chunk_size (e.g., "balances context preservation vs. retriever noise")

---

### Phase 2: Two Retrievers Running in Parallel

**Objective:** Build independent BM25 and vector retrievers; compare outputs to understand retrieval gaps.

**Tasks:**
1. Implement vector retriever:
   ```python
   from langchain.vectorstores import Chroma
   from langchain.embeddings.openai import OpenAIEmbeddings
   
   # Create Chroma index from chunks, persist to disk
   vectorstore = Chroma.from_documents(
       documents=chunks,
       embedding=OpenAIEmbeddings(),
       persist_directory="./chroma_db"
   )
   vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
   ```

2. Implement BM25 retriever:
   ```python
   from langchain.retrievers import BM25Retriever
   
   bm25_retriever = BM25Retriever.from_documents(chunks)
   bm25_retriever.k = 10
   ```

3. Create comparison script (`compare_retrievers.py`):
   - Define 5-10 test queries covering different retrieval challenges:
     - Exact term query (e.g., "cross-entropy loss") → BM25 should excel
     - Paraphrased query (e.g., "how do neural networks minimize error?") → vector should excel
     - Mixed query requiring both
   - For each query, run through both retrievers
   - Print results side-by-side with scores:
     ```
     Query: "cross-entropy loss"
     
     BM25 Results:
     1. [0.92] "... cross-entropy loss is defined as ..." (source.pdf, page 5)
     2. [0.78] "... applying cross-entropy to training ..." (source.pdf, page 8)
     
     Vector Results:
     1. [0.87] "... loss functions in deep learning ..." (source.pdf, page 3)
     2. [0.82] "... minimizing prediction error ..." (source.pdf, page 9)
     ```

4. Document observations:
   - What queries does BM25 excel at?
   - What queries does vector search excel at?
   - Are there queries where both miss relevant docs?

**Deliverables:**
- `src/retrievers.py` — BM25Retriever and vector retriever setup
- `compare_retrievers.py` — comparison script
- `outputs/retriever_comparison.txt` — sample output showing side-by-side results
- `docs/RETRIEVER_ANALYSIS.md` — written analysis of what each retriever catches/misses

**Success Criteria:**
- ✅ Both retrievers return results for test queries (no crashes)
- ✅ Comparison script clearly shows gaps (e.g., BM25 catches exact term query better)
- ✅ Can articulate trade-offs observed (precision vs. recall for each method)

---

### Phase 3: Combine with Reciprocal Rank Fusion

**Objective:** Implement hybrid retrieval that intelligently merges BM25 and vector results without manual weight tuning.

**Key Concept — Reciprocal Rank Fusion (RRF):**
```
RRF(d) = Σ(1 / (k + rank(d))) for all retrievers
where k is a constant (typically 60) and rank is the document's position in that retriever's results
```

Advantage: Combines rankings without needing score normalization (works across different score scales).

**Tasks:**
1. Implement RRF manually (for understanding):
   ```python
   def reciprocal_rank_fusion(bm25_results, vector_results, k=60):
       """
       bm25_results: list of (doc, score) tuples, already ranked
       vector_results: list of (doc, score) tuples, already ranked
       Returns: merged list ranked by RRF score
       """
       rrf_scores = defaultdict(float)
       
       for rank, (doc, _) in enumerate(bm25_results, start=1):
           rrf_scores[doc.page_content] += 1 / (k + rank)
       
       for rank, (doc, _) in enumerate(vector_results, start=1):
           rrf_scores[doc.page_content] += 1 / (k + rank)
       
       # Sort by RRF score, descending
       return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
   ```

2. Alternatively, use LangChain's `EnsembleRetriever`:
   ```python
   from langchain.retrievers import EnsembleRetriever
   
   ensemble_retriever = EnsembleRetriever(
       retrievers=[bm25_retriever, vector_retriever],
       weights=[0.5, 0.5]  # can tune, but RRF-based is more principled
   )
   ```

3. Create test script (`test_hybrid_retriever.py`):
   - Run the same 5-10 test queries through hybrid retriever
   - Compare results:
     - Are top results now from both BM25 and vector?
     - Do gaps from Phase 2 improve?
   - Print output with which retriever "won" each position

4. Tune `k` parameter (if implementing manually):
   - Default k=60 is reasonable; can test k=10, k=60, k=100 if desired
   - Document your choice

**Deliverables:**
- `src/hybrid_retriever.py` — RRF implementation (manual or wrapped EnsembleRetriever)
- `test_hybrid_retriever.py` — test script
- `outputs/hybrid_comparison.txt` — side-by-side comparison: individual vs. hybrid results
- `docs/RRF_DESIGN.md` — explanation of RRF, why it works, parameter choices

**Success Criteria:**
- ✅ Hybrid retriever runs without errors on test queries
- ✅ Results show documents from both BM25 and vector components (not all from one method)
- ✅ Can explain why RRF is better than simple score averaging

---

### Phase 4: Re-ranking

**Objective:** Implement cross-encoder re-ranking to improve precision by reordering hybrid results based on query-document relevance.

**Key Concepts:**
- **Bi-encoder** (vector search): Encodes query and document separately, compares embeddings. Fast, but may miss nuanced relevance.
- **Cross-encoder**: Takes query + document as a pair, produces single relevance score. Slower but more accurate.
- **Re-ranking workflow**: Take top ~10-15 from hybrid retriever, re-rank with cross-encoder, keep top 3-5.

**Tasks:**
1. Set up cross-encoder:
   ```python
   from sentence_transformers import CrossEncoder
   
   model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
   reranker = CrossEncoder(model_name)
   ```

2. Implement re-ranking:
   ```python
   def rerank_results(query, documents, reranker, top_k=5):
       """
       documents: list of Document objects
       reranker: CrossEncoder instance
       Returns: top_k documents reranked by cross-encoder score
       """
       # Prepare query-doc pairs
       pairs = [(query, doc.page_content) for doc in documents]
       
       # Get scores from cross-encoder
       scores = reranker.predict(pairs)
       
       # Sort by score, descending; keep top_k
       ranked = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
       return [doc for doc, score in ranked[:top_k]]
   ```

3. Create full pipeline script (`full_pipeline.py`):
   - Query → Hybrid Retrieval (10-15 results) → Re-ranking (keep 5) → Pass to LLM
   - Log which documents were re-ranked in/out (to understand re-ranking impact)

4. Measure re-ranking impact:
   - Compare top 5 results before/after re-ranking for several queries
   - Document observations: does re-ranking improve relevance? Are results still diverse?

5. Implement LLM Q&A chain:
   ```python
   from langchain.chains import RetrievalQA
   from langchain.chat_models import ChatOpenAI
   from langchain.prompts import PromptTemplate
   
   llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
   
   # Custom prompt with citations
   prompt = PromptTemplate(
       template="...Use the following documents to answer:\n{context}\n\nQuestion: {question}",
       input_variables=["context", "question"]
   )
   
   qa_chain = RetrievalQA.from_chain_type(
       llm=llm,
       chain_type="stuff",
       retriever=hybrid_retriever,  # can wrap with reranking layer
       chain_type_kwargs={"prompt": prompt}
   )
   ```

6. Add citation capability:
   - Track which source document(s) contributed to each LLM answer
   - Print citations with page numbers

**Deliverables:**
- `src/reranker.py` — cross-encoder setup and reranking logic
- `src/qa_chain.py` — LLM Q&A chain with citations
- `full_pipeline.py` — end-to-end test script
- `outputs/reranking_analysis.txt` — before/after re-ranking results for sample queries
- `docs/RERANKING_IMPACT.md` — analysis of how re-ranking changed result order, improved precision

**Success Criteria:**
- ✅ Cross-encoder loads and scores document pairs
- ✅ Full pipeline runs query → retrieval → reranking → LLM answer
- ✅ Citations are tracked and printed
- ✅ Can observe and articulate re-ranking impact (e.g., "top result moved from position 7 to position 1")

---

### Phase 5: Wrap it up for Show-ability

**Objective:** Build interactive UI and documentation for interviews and demonstrations.

**Tasks:**

1. **UI Implementation** — Choose Streamlit (simpler) or Gradio (more flexible):
   
   **Streamlit version:**
   ```python
   import streamlit as st
   
   st.title("Multi-Document QA with Hybrid Search + Re-ranking")
   
   query = st.text_input("Enter your question:")
   
   if query:
       # Run full pipeline
       results = hybrid_retriever.get_relevant_documents(query)
       reranked = rerank_results(query, results[:15], reranker)
       answer = qa_chain.run(query)
       
       st.write("### Answer")
       st.write(answer)
       
       st.write("### Sources")
       for doc in reranked:
           st.write(f"- {doc.metadata['source']} (page {doc.metadata['page']})")
   ```

2. **README** (`README.md`):
   - High-level overview of system
   - Why hybrid search matters (weaknesses of single methods)
   - How RRF combines retrievers
   - Cross-encoder re-ranking explanation
   - Key design choices (chunk size, k parameter, reranker model)
   - Observations from each phase (what you learned)
   - How to run the demo

3. **Documentation** (`docs/`):
   - `CHUNKING_STRATEGY.md` — from Phase 1
   - `RETRIEVER_ANALYSIS.md` — from Phase 2
   - `RRF_DESIGN.md` — from Phase 3
   - `RERANKING_IMPACT.md` — from Phase 4
   - `RUNNING_THE_DEMO.md` — how to run Streamlit UI

4. **Run locally:**
   ```bash
   streamlit run ui/app.py
   ```
   - Test with 5-10 questions covering different retrieval scenarios
   - Verify pipeline runs without errors
   - Check that citations are accurate

5. **Optional: Cohere Rerank API** (instead of sentence-transformers):
   ```python
   import cohere
   
   co = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
   
   results = co.rerank(
       model="rerank-english-v2.0",
       query=query,
       documents=[doc.page_content for doc in documents]
   )
   ```

**Deliverables:**
- `ui/app.py` — Streamlit or Gradio application
- `README.md` — comprehensive project overview and usage
- `docs/RUNNING_THE_DEMO.md` — step-by-step demo instructions
- `docs/DESIGN_DECISIONS.md` — summarize all key choices from phases 0-4
- Tested and working UI that runs locally without errors

**Success Criteria:**
- ✅ UI launches: `streamlit run ui/app.py` works
- ✅ Can enter a query and get an answer with citations
- ✅ README clearly explains architecture and learning objectives
- ✅ You can walk someone through the code and explain each component
- ✅ Observations from each phase are documented (this is what you'll discuss in interviews)

---

## Key Concepts Reference

| Concept | Why It Matters | Where to Learn |
|---------|---------------|----------------|
| **Chunking** | Determines what context each retriever sees; critical for relevance | Phase 1 |
| **BM25** | Keyword-based TF-IDF; catches exact terms vector search misses | Phase 2 |
| **Vector Search** | Semantic; catches paraphrased queries and conceptual matches | Phase 2 |
| **RRF** | Merges heterogeneous rankings without manual weight tuning | Phase 3 |
| **Cross-Encoder** | Pair-wise scoring; more accurate but slower than bi-encoder embeddings | Phase 4 |
| **Re-ranking** | Improves precision by filtering/reordering; trades latency for quality | Phase 4 |
| **Citations** | Critical for production: users need to verify answers against sources | Phase 4-5 |

---

## Testing & Observation Habits

**Print at each phase:**
- Phase 1: Sample chunks (ensure they don't break awkwardly)
- Phase 2: Retriever outputs side-by-side (spot retrieval gaps)
- Phase 3: RRF scores (verify both methods contribute)
- Phase 4: Before/after re-ranking order (quantify improvement)
- Phase 5: Full answer + citations (verify end-to-end works)

**Ask yourself:**
- "Why did I choose this parameter?" (if you can't answer, reconsider)
- "What does this method miss?" (expose gaps early)
- "What happens if I change this?" (experiment, document results)

---

## Interview Talking Points

Be prepared to discuss:

1. **Chunking trade-offs** — "I tested chunk_size=[256, 512, 1024] and chose 1024 because ___"
2. **Why hybrid search** — "BM25 catches exact terms; vector search catches paraphrased queries. Neither alone was sufficient."
3. **RRF over manual weighting** — "RRF is elegant because it doesn't require score normalization; it ranks based on position consensus."
4. **Re-ranking as a precision tool** — "After re-ranking, top-5 results are higher quality, reducing hallucination risk in the LLM."
5. **What you'd improve** — "If I had more time, I'd implement semantic chunking or try different cross-encoders."

---

## Success Metrics (End-of-Project Checklist)

- ✅ 3-5 PDFs ingested and chunked
- ✅ Both BM25 and vector retrievers working independently
- ✅ Hybrid retriever using RRF combines results from both methods
- ✅ Cross-encoder re-ranking reorders top results
- ✅ End-to-end Q&A pipeline (query → answer + citations)
- ✅ Streamlit/Gradio UI functional and tested locally
- ✅ README explains architecture and design choices
- ✅ Can articulate (and demonstrate) why each component matters

---

## Timeline Estimate

- **Phase 0:** 2-3 hours (setup, data selection, environment)
- **Phase 1:** 3-4 hours (chunking experimentation, metadata enrichment)
- **Phase 2:** 2-3 hours (BM25 and vector retrievers, comparison)
- **Phase 3:** 2-3 hours (RRF implementation/integration, testing)
- **Phase 4:** 4-5 hours (re-ranking, LLM chain, citations)
- **Phase 5:** 3-4 hours (UI, documentation, demo refinement)

**Total: ~16-22 hours** (can compress if skipping optional explorations)

---

## Resources

- **LangChain Docs:** https://python.langchain.com/
- **Chroma:** https://www.trychroma.com/
- **Sentence-Transformers (Cross-Encoders):** https://www.sbert.net/docs/usage/semantic_search.html#semantic-search-with-cross-encoders
- **RRF Explanation:** Search "reciprocal rank fusion information retrieval"
- **OpenAI API:** https://platform.openai.com/docs/

---

**Last Updated:** 2026-06-30  
**Version:** 1.0
