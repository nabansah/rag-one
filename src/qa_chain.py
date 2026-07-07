"""
Custom QA chain combining retrieval, re-ranking, and LLM generation.

Pipeline: Query → Hybrid Retrieval (15) → Re-rank (5) → Build Context → LLM Generate Answer
"""

from typing import Dict, List, Tuple
from pathlib import Path
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from src.chunking import load_chunks
from src.retrievers import build_bm25_retriever, build_vector_retriever
from src.hybrid_retriever import hybrid_retrieve
from src.reranker import rerank_results
from src.config import CHAT_MODEL, RERANK_BATCH_SIZE, RERANK_K

# Cache retrievers to avoid rebuilding on each query
_bm25_retriever = None
_vector_retriever = None
_llm = None


def _get_retrievers():
    """Initialize and cache retrievers."""
    global _bm25_retriever, _vector_retriever
    if _bm25_retriever is None or _vector_retriever is None:
        chunks = load_chunks()
        print(f"Initializing retrievers with {len(chunks)} chunks...")
        _bm25_retriever = build_bm25_retriever(chunks)
        _vector_retriever = build_vector_retriever(chunks)
    return _bm25_retriever, _vector_retriever


def _get_llm():
    """Initialize and cache LLM."""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    return _llm


def build_cited_context(documents: List[Document]) -> Tuple[str, List[Dict]]:
    """
    Build a context string from documents with citation markers.

    Each document is numbered [1], [2], etc. for in-text citation.

    Args:
        documents: Re-ranked documents to build context from

    Returns:
        Tuple of (context_string, sources_list)
        - context_string: Documents formatted as "[1] <text>\n\n[2] <text>..."
        - sources_list: List of dicts with source, page, chunk_index for each doc
    """
    context_parts = []
    sources = []

    for i, doc in enumerate(documents, 1):
        # Add document text with citation marker
        context_parts.append(f"[{i}] {doc.page_content}")

        # Track source information
        source_path = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", "unknown")

        sources.append({
            "citation": f"[{i}]",
            "source": Path(source_path).name,
            "page": page,
            "chunk_index": chunk_idx,
            "full_path": source_path
        })

    context = "\n\n".join(context_parts)
    return context, sources


def answer_question(query: str) -> Dict:
    """
    Answer a question using hybrid retrieval, re-ranking, and LLM generation.

    Pipeline:
    1. Hybrid retrieval (BM25 + vector via RRF) → 15 results
    2. Re-rank via cross-encoder → top 5
    3. Build cited context from top 5
    4. Generate answer using LLM with system prompt
    5. Return answer + sources

    Args:
        query: The user's question

    Returns:
        Dictionary with:
        - "answer": Generated answer text
        - "sources": List of source dicts with citation, source, page
        - "retrieval_metadata": Stats about retrieval and re-ranking
    """
    print(f"\n{'='*80}")
    print(f"Query: {query}")
    print(f"{'='*80}")

    # Step 1: Hybrid retrieval
    print("\n[1/4] Running hybrid retrieval (BM25 + Vector via RRF)...")
    bm25_retriever, vector_retriever = _get_retrievers()
    retrieved_docs, retrieval_metadata = hybrid_retrieve(
        bm25_retriever,
        vector_retriever,
        query,
        k=RERANK_BATCH_SIZE
    )
    print(f"  Retrieved {len(retrieved_docs)} documents")

    # Step 2: Re-rank
    print(f"\n[2/4] Re-ranking with cross-encoder (top {RERANK_K})...")
    reranked_docs = rerank_results(query, retrieved_docs, top_k=RERANK_K)
    reranked_docs_only = [doc for doc, score in reranked_docs]
    print(f"  Re-ranked to {len(reranked_docs_only)} documents")

    # Log re-ranking impact
    print("\n  Re-ranking position changes:")
    original_positions = {}
    for idx, doc in enumerate(retrieved_docs, 1):
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.metadata.get("chunk_index"))
        original_positions[key] = idx

    for new_pos, (doc, score) in enumerate(reranked_docs, 1):
        key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.metadata.get("chunk_index"))
        old_pos = original_positions.get(key, "new")
        print(f"    Position {new_pos}: score={score:.4f}, was position {old_pos}")

    # Step 3: Build cited context
    print(f"\n[3/4] Building cited context...")
    context, sources = build_cited_context(reranked_docs_only)

    # Step 4: Generate answer with LLM
    print(f"\n[4/4] Generating answer with LLM...")
    llm = _get_llm()

    system_prompt = """You are a helpful assistant answering questions based on provided documents.

Use the provided context to answer the user's question. If information is in the documents,
cite it using [1], [2], etc. markers that correspond to the source documents.

If the question cannot be answered from the provided context, say so explicitly.

Answer concisely and directly."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Context:\n\n{context}\n\nQuestion: {query}")
    ]

    response = llm.invoke(messages)
    answer = response.content

    print(f"\nAnswer generated successfully.")

    # Compile retrieval metadata
    retrieval_metadata["reranked_count"] = len(reranked_docs_only)
    retrieval_metadata["reranking_scores"] = {
        sources[i]["citation"]: score
        for i, (_, score) in enumerate(reranked_docs)
    }

    return {
        "answer": answer,
        "sources": sources,
        "retrieval_metadata": retrieval_metadata
    }


if __name__ == "__main__":
    # Simple test
    result = answer_question("What are machine learning algorithms?")
    print("\n" + "="*80)
    print("FINAL ANSWER")
    print("="*80)
    print(result["answer"])
    print("\n" + "="*80)
    print("SOURCES")
    print("="*80)
    for src in result["sources"]:
        print(f"{src['citation']} {src['source']} (page {src['page']})")
