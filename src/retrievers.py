from pathlib import Path
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from src.config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL, VECTOR_K, BM25_K


def build_vector_retriever(chunks, persist_directory=None, k=VECTOR_K):
    """
    Build a vector retriever using Chroma and OpenAI embeddings.

    Reuses existing Chroma index if present; otherwise creates a new one from documents.
    """
    if persist_directory is None:
        persist_directory = CHROMA_PERSIST_DIR

    persist_directory = Path(persist_directory)

    # Check if Chroma index already exists
    chroma_index_file = persist_directory / "index.pkl"

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    if chroma_index_file.exists():
        # Reload from persisted index
        print(f"Loading existing Chroma index from {persist_directory}")
        vectorstore = Chroma(
            persist_directory=str(persist_directory),
            embedding_function=embeddings
        )
    else:
        # Create new index from documents
        print(f"Creating new Chroma index from {len(chunks)} documents")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(persist_directory),
            collection_metadata={"hnsw:space": "cosine"}
        )

    return vectorstore.as_retriever(search_kwargs={"k": k})


def build_bm25_retriever(chunks, k=BM25_K):
    """
    Build a BM25 retriever from documents.

    BM25 is an in-memory retriever that scores documents based on keyword overlap.
    """
    print(f"Building BM25 retriever from {len(chunks)} documents")
    return BM25Retriever.from_documents(chunks, k=k)
