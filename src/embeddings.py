from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Qdrant
from src.config import EMBEDDING_MODEL, VECTOR_DB_DIR, KNOWLEDGE_CATEGORIES
import os

# Khởi tạo mô hình Embedding
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def get_vector_store(category: str):
    """Lấy hoặc tạo mới Vector Store cho từng loại kiến thức."""
    if category not in KNOWLEDGE_CATEGORIES:
        raise ValueError(f"Category {category} không hợp lệ.")
        
    db_path = os.path.join(VECTOR_DB_DIR, f"{category}_db")
    
    # Khởi tạo Qdrant (Local mode)
    vector_store = Qdrant.from_texts(
        texts=["Khởi tạo bộ nhớ"], 
        embedding=embeddings,
        path=db_path,
        collection_name=category
    )
    return vector_store

# Khởi tạo sẵn các retriever
retrievers = {
    cat: get_vector_store(cat).as_retriever(search_kwargs={"k": 5}) 
    for cat in KNOWLEDGE_CATEGORIES
}