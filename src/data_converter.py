import os
from pathlib import Path

# Kiểm tra thư viện
try:
    import pymupdf4llm
except ImportError:
    raise ImportError("Vui lòng cài đặt pymupdf4llm: pip install pymupdf4llm")
    
try:
    import mammoth
except ImportError:
    raise ImportError("Vui lòng cài đặt mammoth: pip install mammoth")

# Import các hằng số từ file config
from src.config import DATA_DIR, MARKDOWN_DIR, KNOWLEDGE_CATEGORIES

def convert_pdf_to_md(pdf_path: str, output_md_path: str):
    """Chuyển PDF sang Markdown (Tối ưu cho LLM/RAG)."""
    try:
        md_text = pymupdf4llm.to_markdown(pdf_path)
        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_text)
        print(f"  ✅ Chuyển PDF thành công: {os.path.basename(pdf_path)}")
    except Exception as e:
        print(f"  ❌ Lỗi khi chuyển đổi PDF {pdf_path}: {e}")

def convert_docx_to_md(docx_path: str, output_md_path: str):
    """Chuyển Word sang Markdown, giữ lại các Heading."""
    try:
        with open(docx_path, "rb") as docx_file:
            result = mammoth.convert_to_markdown(docx_file)
            with open(output_md_path, "w", encoding="utf-8") as f:
                f.write(result.value)
        print(f"  ✅ Chuyển DOCX thành công: {os.path.basename(docx_path)}")
    except Exception as e:
        print(f"  ❌ Lỗi khi chuyển đổi DOCX {docx_path}: {e}")

def process_all_raw_files():
    """
    Quét qua các thư mục con (theory, market, policy) trong data/raw.
    Chuyển đổi file và lưu vào thư mục con tương ứng trong data/markdowns.
    """
    raw_dir = os.path.join(DATA_DIR, "raw")
    
    # Duyệt qua từng luồng danh mục kiến thức đã cấu hình
    for category in KNOWLEDGE_CATEGORIES:
        category_raw_dir = os.path.join(raw_dir, category)
        category_md_dir = os.path.join(MARKDOWN_DIR, category)
        
        # 1. Kiểm tra thư mục con trong raw có tồn tại không
        if not os.path.exists(category_raw_dir):
            print(f"⚠️ Thư mục '{category_raw_dir}' không tồn tại. Đang tự động tạo...")
            os.makedirs(category_raw_dir, exist_ok=True)
            continue # Chuyển sang category tiếp theo vì thư mục này chưa có file
            
        # 2. Đảm bảo thư mục con đích (markdowns/...) tồn tại
        os.makedirs(category_md_dir, exist_ok=True)
        
        # Lấy danh sách các file trong thư mục category hiện tại
        files_in_category = os.listdir(category_raw_dir)
        
        if not files_in_category:
            print(f"📂 Thư mục '{category}' đang trống.")
            continue
            
        print(f"\n📁 ĐANG XỬ LÝ THƯ MỤC: {category.upper()}")
        print("-" * 30)
        
        for filename in files_in_category:
            file_path = os.path.join(category_raw_dir, filename)
            
            # Bỏ qua nếu là thư mục con (chỉ xử lý file)
            if os.path.isdir(file_path):
                continue
                
            file_stem = Path(filename).stem
            output_md_path = os.path.join(category_md_dir, f"{file_stem}.md")
            
            # Bỏ qua nếu file Markdown đã tồn tại để tiết kiệm thời gian chạy lại
            if os.path.exists(output_md_path):
                print(f"  ⏭️ Bỏ qua (đã tồn tại): {filename}")
                continue
                
            # Thực hiện chuyển đổi dựa trên đuôi file
            if filename.lower().endswith(".pdf"):
                convert_pdf_to_md(file_path, output_md_path)
            elif filename.lower().endswith((".docx", ".doc")):
                convert_docx_to_md(file_path, output_md_path)
            else:
                print(f"  ⚠️ Bỏ qua định dạng không hỗ trợ: {filename}")

if __name__ == "__main__":
    print("="*60)
    print("BẮT ĐẦU QUÁ TRÌNH CHUYỂN ĐỔI TỪ RAW (PHÂN LOẠI) SANG MARKDOWN")
    print("="*60)
    process_all_raw_files()
    print("="*60)
    print("HOÀN TẤT!")