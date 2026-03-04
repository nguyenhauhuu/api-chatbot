import os
import gc
from uuid import uuid4

from langchain_community.embeddings import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    VectorParams,
    Distance,
    SparseVectorParams
)

from src.config import (
    KNOWLEDGE_CATEGORIES,
    MARKDOWN_DIR,
    EMBEDDING_MODEL,
    QDRANT_API_KEY,
    QDRANT_URL
)

from src.document_processing import load_and_chunk_single_file


# =========================================================
# CONFIG
# =========================================================

BATCH_SIZE = 32
INDEXING_THRESHOLD = 20000


# =========================================================
# BUILD VECTOR DATABASE (NATIVE HYBRID)
# =========================================================

def build_vector_databases():

    print("=" * 60)
    print("BUILD NATIVE HYBRID VECTOR DATABASE")
    print("=" * 60)

    # -----------------------------------------------------
    # Load dense embedding model
    # -----------------------------------------------------

    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "batch_size": BATCH_SIZE,
            "normalize_embeddings": True
        }
    )

    vector_size = embeddings.client.get_sentence_embedding_dimension()

    print("Dense vector size:", vector_size)

    # -----------------------------------------------------
    # Load sparse BM25 model
    # -----------------------------------------------------

    print("Loading sparse BM25 encoder...")

    sparse_model = SparseTextEmbedding("Qdrant/bm25")

    print("Sparse encoder ready\n")

    # -----------------------------------------------------
    # Qdrant client
    # -----------------------------------------------------

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=120
    )

    # -----------------------------------------------------
    # Process each category
    # -----------------------------------------------------

    for category in KNOWLEDGE_CATEGORIES:

        print(f"\nProcessing category: {category}")
        print("-" * 40)

        if client.collection_exists(category):
            print("Deleting old collection...")
            client.delete_collection(category)

        # Create hybrid collection
        client.create_collection(
            collection_name=category,
            vectors_config={
                "dense": VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                    on_disk=True
                )
            },
            sparse_vectors_config={
                "bm25": SparseVectorParams()
            },
            optimizers_config={
                "indexing_threshold": INDEXING_THRESHOLD
            }
        )

        print("Collection created")

        md_dir = os.path.join(MARKDOWN_DIR, category)

        if not os.path.exists(md_dir):
            print("Markdown folder not found")
            continue

        total_inserted = 0

        # -------------------------------------------------
        # Process markdown files
        # -------------------------------------------------

        for filename in os.listdir(md_dir):

            if not filename.endswith(".md"):
                continue

            file_path = os.path.join(md_dir, filename)

            print(f"\nFile: {filename}")

            docs = load_and_chunk_single_file(file_path, category)

            if not docs:
                print("No chunks")
                continue

            print("Chunks:", len(docs))

            texts = [doc.page_content for doc in docs]
            metadatas = [doc.metadata for doc in docs]

            # -------------------------------------------------
            # Dense embeddings
            # -------------------------------------------------

            print("Embedding dense vectors...")
            dense_vectors = embeddings.embed_documents(texts)

            # -------------------------------------------------
            # Sparse embeddings
            # -------------------------------------------------

            print("Embedding sparse vectors...")
            sparse_vectors = list(sparse_model.embed(texts))

            # -------------------------------------------------
            # Upsert
            # -------------------------------------------------

            print("Upserting points...")

            points = []

            for i in range(len(texts)):
                points.append({
                    "id": uuid4().hex,
                    "vector": {
                        "dense": dense_vectors[i],
                        "bm25": {
                            "indices": sparse_vectors[i].indices,
                            "values": sparse_vectors[i].values,
                        }
                    },
                    "payload": {
                        **metadatas[i],
                        "text": texts[i]
                    }
                })

            client.upsert(
                collection_name=category,
                points=points
            )

            total_inserted += len(points)
            print("Inserted:", total_inserted)

            # Cleanup memory
            del docs
            del texts
            del metadatas
            del dense_vectors
            del sparse_vectors
            del points

            gc.collect()

        print("\nCategory finished:", category)

        # Enable indexing
        print("Building index...")

        client.update_collection(
            collection_name=category,
            optimizer_config={
                "indexing_threshold": 0
            }
        )

        print("Index built")

    print("\nALL NATIVE HYBRID VECTOR DATABASE READY")


# =========================================================
# HYBRID SEARCH (RRF FUSION)
# =========================================================

def hybrid_search(query, category, top_k=5):

    # Load models again (or pass globally)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    sparse_model = SparseTextEmbedding("Qdrant/bm25")

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )

    # Dense query vector
    dense_query = embeddings.embed_query(query)

    # Sparse query vector
    sparse_query = list(sparse_model.embed([query]))[0]

    results = client.query_points(
        collection_name=category,
        prefetch=[
            {
                "query": dense_query,
                "using": "dense",
                "limit": 20
            },
            {
                "query": {
                    "indices": sparse_query.indices,
                    "values": sparse_query.values,
                },
                "using": "bm25",
                "limit": 20
            }
        ],
        query={
            "fusion": "rrf"
        },
        limit=top_k
    )

    return [point.payload["text"] for point in results.points]


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    build_vector_databases()