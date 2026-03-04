# src/vector_store.py

from langchain_community.embeddings import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient

from src.config import (
    EMBEDDING_MODEL,
    QDRANT_API_KEY,
    QDRANT_URL
)

print("Loading dense embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

print("Loading sparse BM25 model...")
sparse_model = SparseTextEmbedding("Qdrant/bm25")

print("Connecting Qdrant...")
client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=60
)

print("Vector store ready.\n")