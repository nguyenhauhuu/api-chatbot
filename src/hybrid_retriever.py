from typing import List

from langchain_core.documents import Document
from qdrant_client.models import FusionQuery

from src.vector_store import embeddings, sparse_model, client


# =========================================================
# NATIVE HYBRID RETRIEVAL (RETURN DOCUMENT)
# =========================================================

def hybrid_retrieve(
    query: str,
    category: str,
    top_k: int = 5,
    prefetch_limit: int = 20
) -> List[Document]:
    """
    Hybrid Retrieval using:
    - Dense embedding (E5)
    - Sparse BM25
    - RRF fusion in Qdrant

    Always returns List[Document]
    """

    dense_query = embeddings.embed_query(
        f"query: {query}"
    )

    sparse_query = list(
        sparse_model.embed([query])
    )[0]

    results = client.query_points(
        collection_name=category,
        prefetch=[
            {
                "query": dense_query,
                "using": "dense",
                "limit": prefetch_limit
            },
            {
                "query": {
                    "indices": sparse_query.indices,
                    "values": sparse_query.values
                },
                "using": "bm25",
                "limit": prefetch_limit
            }
        ],
        query=FusionQuery(fusion="rrf"),
        limit=top_k
    )

    docs = []

    for point in results.points:

        payload = point.payload or {}

        text = payload.get("text", "")

        metadata = {
            "category": payload.get("category"),
            "source": payload.get("source"),
            "score": point.score
        }

        docs.append(
            Document(
                page_content=text,
                metadata=metadata
            )
        )

    return docs


# =========================================================
# FULL RESULT (DEBUG MODE)
# =========================================================

def hybrid_retrieve_full(
    query: str,
    category: str,
    top_k: int = 5,
    prefetch_limit: int = 20
) -> List[Document]:
    """
    Debug version.
    Return Document but keep score metadata.
    """

    dense_query = embeddings.embed_query(
        f"query: {query}"
    )

    sparse_query = list(
        sparse_model.embed([query])
    )[0]

    results = client.query_points(
        collection_name=category,
        prefetch=[
            {
                "query": dense_query,
                "using": "dense",
                "limit": prefetch_limit
            },
            {
                "query": {
                    "indices": sparse_query.indices,
                    "values": sparse_query.values
                },
                "using": "bm25",
                "limit": prefetch_limit
            }
        ],
        query=FusionQuery(fusion="rrf"),
        limit=top_k
    )

    docs = []

    for point in results.points:

        payload = point.payload or {}

        text = payload.get("text", "")

        metadata = {
            "category": payload.get("category"),
            "source": payload.get("source"),
            "score": point.score
        }

        docs.append(
            Document(
                page_content=text,
                metadata=metadata
            )
        )

    return docs