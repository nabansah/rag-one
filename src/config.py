import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Data directories
PDF_DIR = BASE_DIR / "src" / "data"  # Current location of PDFs
CHUNK_DIR = BASE_DIR / "data" / "chunks"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "outputs"

# Create directories if they don't exist
CHUNK_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model names
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# OpenAI API Key (loaded from .env)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Chunking parameters
CHUNK_SIZE = 1024
CHUNK_OVERLAP = 100

# Retriever parameters
VECTOR_K = 10
BM25_K = 10

# Re-ranking parameters
RERANK_K = 5
RERANK_BATCH_SIZE = 15
