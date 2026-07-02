# Retriever Analysis: BM25 vs. Vector Search

## Overview

This phase implements two parallel retrieval methods and compares their effectiveness:

1. **BM25 Retriever**: Probabilistic keyword-based search using Okapi BM25 algorithm
2. **Vector Retriever**: Semantic search using dense vector embeddings (OpenAI text-embedding-3-small)

## BM25 Retriever

### Approach
- **Algorithm**: Okapi BM25, a probabilistic ranking function that scores documents based on keyword frequency and inverse document frequency (IDF)
- **Implementation**: `langchain_community.retrievers.BM25Retriever`
- **Key Properties**:
  - In-memory, deterministic scoring
  - Fast inference (no ML model required)
  - Exact-term matching advantages
  - No latency or API cost for retrieval
  - Built from persisted chunks (`data/chunks/chunks.pkl`)

### Strengths
- Excellent for exact-match and keyword-heavy queries
- Fast inference with no external dependencies
- Robust for factual queries with specific terminology
- Consistent behavior across runs

### Weaknesses
- No semantic understanding
- Sensitive to query phrasing
- Poor performance on paraphrased or conceptually similar queries
- Cannot handle synonyms or related concepts implicitly

## Vector Retriever

### Approach
- **Embedding Model**: OpenAI `text-embedding-3-small`
- **Vector Store**: Chroma with cosine similarity
- **Implementation**: `langchain_chroma.Chroma` + `langchain_openai.OpenAIEmbeddings`
- **Key Properties**:
  - Persisted Chroma index (`chroma_db/`) to avoid re-embedding
  - Semantic similarity matching
  - Dense vector representations
  - Cosine distance scoring

### Strengths
- Captures semantic meaning and intent
- Handles paraphrased and conceptually related queries well
- Robust to synonyms and related terms
- Generalization across different phrasings of the same concept

### Weaknesses
- Higher latency due to API calls for embedding generation
- API costs for embeddings
- Sensitive to quality of embedding model
- Can miss exact-term matches if semantically distant

## Hybrid Approach (Phase 3)

BM25 and vector search have complementary strengths. A hybrid approach using **Reciprocal Rank Fusion (RRF)** will:
- Combine rankings from both methods
- Deduplicate results by composite key (source, page, chunk_index)
- Normalize scores to the [0, 1] range
- Produce fused rankings that leverage both exact-match and semantic understanding

## Test Queries

The `compare_retrievers.py` script tests both retrievers on 8 queries spanning:

1. **Exact-term queries**: "machine learning algorithms"
2. **Paraphrased queries**: "how do neural networks work" vs. a more technical variant
3. **Mixed queries**: "artificial intelligence applications"
4. **Specific methodologies**: "training and optimization"
5. **Domain-specific terms**: "natural language processing"

## Running the Comparison

```bash
python compare_retrievers.py
```

Output is written to `outputs/retriever_comparison.txt` with:
- BM25 results for each query
- Vector search results with similarity scores
- Overlap analysis showing which documents each method retrieved

## Configuration

Key parameters defined in `src/config.py`:

```python
VECTOR_K = 10  # Number of top vector results
BM25_K = 10    # Number of top BM25 results
EMBEDDING_MODEL = "text-embedding-3-small"
```

These are configurable for tuning retriever behavior.

## Persistence Strategy

- **Vector Index**: Chroma stores embeddings in `chroma_db/` to avoid re-embedding on subsequent runs
- **Chunk Data**: `data/chunks/chunks.pkl` is the canonical source for both retrievers
- **Idempotency**: Vector retriever checks if Chroma index exists before embedding — saves API costs

## Design Decisions

1. **Separate k values**: Both retrievers configured with k=10 to retrieve the top 10 candidates before fusion
2. **Retriever vs. VectorStore**: `compare_retrievers.py` uses `.as_retriever()` for BM25 and direct `.similarity_search_with_score()` for vector search to expose relevance scores
3. **Embedding persistence**: Chroma index is persisted to avoid re-embedding costs; can be regenerated from `data/chunks/chunks.pkl`
4. **Composite deduplication key**: Phase 3 will use (source, page, chunk_index) to identify duplicate chunks across retrievers
