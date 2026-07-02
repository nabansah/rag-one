#!/usr/bin/env python3
"""Run the complete chunking pipeline."""
from src.chunking import load_pdfs, chunk_documents, save_chunks
from src.config import PDF_DIR, CHUNK_DIR

if __name__ == "__main__":
    print(f"Loading PDFs from {PDF_DIR}...")
    docs = load_pdfs(PDF_DIR)
    print(f"Loaded {len(docs)} pages total\n")

    # print(f"Chunking documents (size={1024}, overlap={100})...")
    # chunks = chunk_documents(docs, chunk_size=1024, chunk_overlap=100)

    # print(f"Chunking documents (size={256}, overlap={25})...")
    # chunks = chunk_documents(docs, chunk_size=256, chunk_overlap=25)

    print(f"Chunking documents (size={2046}, overlap={256})...")
    chunks = chunk_documents(docs, chunk_size=2046, chunk_overlap=256)


    print(f"Created {len(chunks)} chunks\n")

    print(f"Saving chunks to {CHUNK_DIR / 'chunks.pkl'}...")
    save_chunks(chunks, CHUNK_DIR / "chunks.pkl")
    print("Done!")
