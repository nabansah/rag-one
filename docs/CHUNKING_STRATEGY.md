# Chunking Strategy

## Documents

- **10k.pdf** — 21 pages (financial disclosure)
- **Indian-painting-art-research.pdf** — 8 pages (research paper)
- **Total:** 29 pages → 105 chunks

## Chosen Parameters

- **chunk_size:** 1024 characters
- **chunk_overlap:** 100 characters

## Rationale

### Chunk Size (1024 chars)
- Approximately 200–250 words per chunk, suitable for both dense financial text (10-K filings) and research prose (art history).
- Preserves semantic boundaries: a typical paragraph or concept fits within one chunk, reducing truncated context.
- Avoids over-fragmentation: 512-char chunks would risk breaking mid-sentence on dense sections; 1024 balances granularity with cohesion.

### Overlap (100 chars)
- Critical for continuous dense content (e.g., multi-sentence definitions in 10-Ks, paragraph transitions in research).
- Ensures concepts split across chunk boundaries remain accessible to retrievers: a query targeting the end of one chunk will still see the start of the next.
- 100 chars (~20 words) is minimal enough to avoid duplicate scoring in reranking, but sufficient to maintain semantic continuity.

## Exploration Process

Tested three parameter combinations:
- 256 chars, 0 overlap — too granular; loss of context
- 512 chars, 64 overlap — reasonable but splits mid-concept on technical language
- **1024 chars, 100 overlap** — retained; balances cohesion & retrieval coverage

## Metadata Preserved

Each chunk retains:
- `source` — filename (e.g., "10k.pdf")
- `page` — page number (0-indexed per `PyPDFLoader`)
- `chunk_index` — sequential position in the full chunk list (for deduplication in hybrid retrieval)

## Output

Persisted to `data/chunks/chunks.pkl` — loaded by BM25 retriever (Phase 2) and hybrid merger (Phase 3).
