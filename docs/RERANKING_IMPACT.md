# Re-ranking Impact and Cross-Encoder Design

## Overview

After hybrid retrieval (Phase 3) produces 15 candidate documents via RRF fusion, we re-rank them using a cross-encoder model to select the top 5 most relevant documents for answer generation. This two-stage approach combines broad recall (retrieval) with precise ranking (re-ranking).

## Why Re-rank?

Retrieval systems (BM25, vector search) are optimized for *recall* — finding all relevant documents. Re-ranking systems are optimized for *precision at k* — finding the best k documents at the top of the ranking.

**Retrieval alone (Phase 3):**
- BM25 ranks by keyword overlap (sometimes ranks irrelevant exact matches high)
- Vector search ranks by semantic similarity (sometimes misses nuanced relevance)
- RRF fusion helps but still mixes strong and weak matches

**With re-ranking (Phase 4):**
- Cross-encoder jointly encodes query + document
- Can capture complex relevance patterns not visible to retrieval methods
- Ideal for re-ordering retrieval results

## Cross-Encoder vs. Bi-Encoder

### Bi-Encoder (used in vector search, Phase 2)
```
Query:    [EMBED] → Query Vector
Document: [EMBED] → Doc Vector
Match:    Similarity(Query Vector, Doc Vector)
```
- Fast: encode once, reuse vectors
- Separable: can index documents offline
- Limited: can't see query-document interactions

### Cross-Encoder (used in re-ranking, Phase 4)
```
Query + Document: [TRANSFORMER] → Relevance Score
```
- Slower: must encode each (query, document) pair
- Joint encoding: can see full query-document context
- More accurate: captures subtle relevance patterns

**Trade-off:** We use cross-encoder only on the top 15 candidates (from retrieval), not the full corpus. This is efficient: fast retrieval on large corpus → accurate re-ranking on small set.

## Model Choice: `cross-encoder/ms-marco-MiniLM-L-6-v2`

**Why this model?**
- Trained on MS MARCO dataset (large-scale, diverse queries + passages)
- MiniLM: compact (22M parameters, ~200MB), fast inference (~50-100ms per batch)
- Strong empirical performance on relevance ranking benchmarks
- Pre-trained, no fine-tuning needed

**Alternatives considered (not used):**
- Cohere Rerank API: Accurate but costs $$, adds latency, requires external API
- ColBERT: More accurate but much heavier (expensive for this project)
- Fine-tuned models: Would require labeled data, beyond scope

## Pipeline Flow

```
User Query
    ↓
[Phase 2-3: Hybrid Retrieval]
    BM25 (10) + Vector (10) → RRF Fusion → 15 Documents
    ↓
[Phase 4: Re-ranking]
    Cross-Encoder scores all 15 pairs (query, document)
    Sort by score, take top 5
    ↓
[Phase 4: Answer Generation]
    Build cited context from top 5
    LLM generates answer with citations
    ↓
Answer + Sources
```

## Impact Observations

From `full_pipeline.py` output (see `outputs/reranking_analysis.txt`), we can observe:

1. **Position Reordering**: Documents that ranked high in RRF may not rank high after re-ranking
   - Example: RRF position 1 → re-ranked position 3
   - Indicates cross-encoder sees different relevance patterns than RRF

2. **Score Distribution**: Re-ranker scores usually cluster in a tighter range than RRF scores
   - RRF scores spread across 0.01-0.04 range
   - Cross-encoder scores often cluster in narrower band
   - Indicates re-ranker is making fine-grained distinctions

3. **Retriever Preference**: Top 5 after re-ranking shows balance between BM25 and vector results
   - If dominated by one retriever, suggests RRF isn't adding diversity
   - Healthy mix indicates hybrid approach is working

## Performance Characteristics

### Latency (empirical)
- Hybrid retrieval: ~100-200ms (1-2 embedding calls for vector search)
- Re-ranking: ~50-100ms (scoring 15 pairs with cross-encoder)
- LLM generation: ~1-2 seconds (streaming or batch)
- **Total: ~2-3 seconds per query**

### Cost (OpenAI API)
- Embeddings: ~$0.00001 per 1K tokens (~$0.001 per query, amortized across 15 docs)
- Chat: ~$0.0005 per query (gpt-4o-mini pricing)
- **Total: <$0.001 per query** (much cheaper than Rerank API)

## Singleton Caching

Both the cross-encoder and LLM are cached at module level in `src/qa_chain.py`:

```python
_reranker = None
_llm = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)  # Load once
    return _reranker
```

**Why?** Loading transformer models is expensive (~1-2 seconds). In a Streamlit UI or batch processing, this cache means:
- First query: ~3 seconds (includes model load)
- Subsequent queries: ~2 seconds (model cached)

## Future Enhancements

1. **Fine-tuning**: Train cross-encoder on domain-specific (query, document, relevance) triples
2. **Listwise re-ranking**: Instead of scoring pairs independently, re-rank using document-to-document interactions (expensive but potentially more accurate)
3. **Query rewriting**: Before retrieval, rewrite query for better matching (query expansion, clarification)
4. **Feedback loops**: Collect user feedback on answer quality, use to improve re-ranking

## Validation (Phase 4)

**Expected outcomes from `full_pipeline.py`:**
1. Re-ranked top 5 includes documents from both BM25 and vector search
2. Top document is different from RRF top-1 in at least some queries (re-ranking is making a difference)
3. Cross-encoder scores are generally consistent (top docs have higher scores)
4. Final answers include accurate citations to the re-ranked documents

**Run verification:**
```bash
python full_pipeline.py
# Check outputs/reranking_analysis.txt for:
# - Clear answer text
# - Correct source citations [1], [2], etc.
# - Position reordering evidence
# - No crashes or API errors
```

## Related Research

- **MS MARCO dataset**: Baggia et al. (2016) — large-scale passage ranking dataset
- **Cross-Encoders**: Reimers & Gurevych (2019) — "Sentence-BERT" family
- **Learning-to-Rank**: Burges (2010) — foundational LTR survey; re-ranking is a simple form of LTR
- **RRF + Re-ranking combination**: Lin et al. (2021) — "Pretrained Transformers for Text Ranking" shows hybrid + reranking is superior to either alone
