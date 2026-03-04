import os
from dotenv import load_dotenv

# Tải biến môi trường từ file .env
load_dotenv()

# Đường dẫn thư mục
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MARKDOWN_DIR = os.path.join(DATA_DIR, "markdowns")
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_db")

# Phân loại luồng dữ liệu hỗ trợ doanh nghiệp
KNOWLEDGE_CATEGORIES = ["theory", "market", "policy"]

QDRANT_URL = os.getenv("QDRANT_URL")

# API Keys (Lấy từ .env)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


KAGGLE_LLM_URL = os.getenv("KAGGLE_LLM_URL")

# Cấu hình Model
EMBEDDING_MODEL = "intfloat/multilingual-e5-small" # Mô hình embedding tiếng Việt
#https://arxiv.org/html/2507.21500v1
LLM_MODEL_NAME = "Qwen/Qwen3-4B-Instruct" # Hoặc model bạn đã fine-tune