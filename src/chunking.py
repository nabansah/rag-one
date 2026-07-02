import pickle
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import PDF_DIR, CHUNK_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_pdfs(pdf_dir: Path = PDF_DIR):
    """Load all PDFs from a directory using PyPDFLoader."""
    docs = []
    pdf_dir = Path(pdf_dir)

    for pdf_file in pdf_dir.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf_file))
        loaded_docs = loader.load()
        docs.extend(loaded_docs)
        print(f"Loaded {len(loaded_docs)} pages from {pdf_file.name}")

    return docs


def chunk_documents(docs, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
    """Chunk documents with metadata preservation."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = splitter.split_documents(docs)

    # Add chunk_index to metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks


def save_chunks(chunks, output_path: Path = CHUNK_DIR / "chunks.pkl"):
    """Save chunks to pickle file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks(input_path: Path = CHUNK_DIR / "chunks.pkl"):
    """Load chunks from pickle file."""
    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Chunks file not found at {input_path}")

    with open(input_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"Loaded {len(chunks)} chunks from {input_path}")
    return chunks
