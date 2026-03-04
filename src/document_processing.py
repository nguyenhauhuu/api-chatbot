import os
import re
from typing import List
from pathlib import Path

import pymupdf4llm
import mammoth

from langchain_core.documents import Document
from langchain.text_splitter import TextSplitter
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter



# =========================================================
# PDF -> MARKDOWN
# =========================================================

def pdf_to_markdown(pdf_path: str, output_md_path: str):

    try:
        md_text = pymupdf4llm.to_markdown(pdf_path)

        with open(output_md_path, "w", encoding="utf-8") as f:
            f.write(md_text)

        print(f"✅ Converted: {os.path.basename(pdf_path)}")
        return True

    except Exception as e:
        print(f"❌ PDF convert error {pdf_path}: {e}")
        return False


# =========================================================
# DOCX -> MARKDOWN
# =========================================================

def docx_to_markdown(docx_path: str, output_md_path: str):

    try:

        with open(docx_path, "rb") as docx_file:

            result = mammoth.convert_to_markdown(docx_file)

            md_text = result.value

            with open(output_md_path, "w", encoding="utf-8") as f:
                f.write(md_text)

        print(f"✅ Converted: {os.path.basename(docx_path)}")

        return True

    except Exception as e:
        print(f"❌ DOCX convert error {docx_path}: {e}")
        return False


# =========================================================
# RAW DIRECTORY PROCESS
# =========================================================

def process_raw_directory(raw_dir: str, markdown_dir: str):

    if not os.path.exists(markdown_dir):
        os.makedirs(markdown_dir)

    for filename in os.listdir(raw_dir):

        file_path = os.path.join(raw_dir, filename)
        file_stem = Path(filename).stem

        output_md_path = os.path.join(markdown_dir, f"{file_stem}.md")

        if os.path.exists(output_md_path):
            continue

        if filename.lower().endswith(".pdf"):
            pdf_to_markdown(file_path, output_md_path)

        elif filename.lower().endswith((".docx", ".doc")):
            docx_to_markdown(file_path, output_md_path)


# =========================================================
# LAW TEXT SPLITTER
# =========================================================

class LawTextSplitter(TextSplitter):
    """
    Split văn bản luật theo Điều.

    - Giữ nguyên tiêu đề Điều
    - Thêm newline sau tiêu đề
    - Chunk semantic ổn định cho RAG
    """

    def __init__(self, chunk_size: int = 900, chunk_overlap: int = 150):

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap phải nhỏ hơn chunk_size")

        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # match tiêu đề Điều trong markdown
        self.dieu_pattern = r'\*\*Điều\s+\d+[^\n]*\*\*'

    # ---------------------------------------------------------
    # MAIN SPLIT
    # ---------------------------------------------------------
    def split_text(self, text: str) -> List[str]:

        # tách theo Điều
        dieu_splits = re.split(f'(?={self.dieu_pattern})', text)

        dieu_splits = [split.strip() for split in dieu_splits if split.strip()]

        chunks = []

        for dieu in dieu_splits:

            title_match = re.search(self.dieu_pattern, dieu)

            if title_match:

                title = title_match.group(0)

                # bỏ markdown bold **
                clean_title = re.sub(r'\*+', '', title).strip()

                content = dieu[len(title):].strip()

                sub_chunks = self._safe_split(content)

                for chunk in sub_chunks:

                    if chunk:
                        chunks.append(f"{clean_title}\n{chunk}")

            else:

                chunks.extend(self._safe_split(dieu))

        return chunks

    # ---------------------------------------------------------
    # SAFE SPLIT
    # ---------------------------------------------------------
    def _safe_split(self, text: str) -> List[str]:

        chunks = []

        text_length = len(text)
        start = 0

        while start < text_length:

            end = min(start + self.chunk_size, text_length)

            chunk = text[start:end]

            # tránh cắt giữa dòng
            if end < text_length:

                last_newline = chunk.rfind("\n")

                if last_newline > 0:
                    end = start + last_newline
                    chunk = text[start:end]

            chunks.append(chunk.strip())

            if end >= text_length:
                break

            new_start = end - self.chunk_overlap

            if new_start <= start:
                new_start = end

            start = new_start

        return chunks


# =========================================================
# STRUCTURED MARKDOWN SPLITTER
# =========================================================

class StructuredMarkdownSplitter:

    def __init__(self, chunk_size=1100, chunk_overlap=150):

        self.headers_to_split_on = [
            ("#", "header_1"),
            ("##", "header_2"),
            ("###", "header_3"),
            ("####", "header_4"),
        ]

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def split_document(self, text):

        # split theo header
        header_chunks = self.header_splitter.split_text(text)

        # split nhỏ thêm nếu cần
        final_chunks = self.text_splitter.split_documents(header_chunks)

        return final_chunks


# =========================================================
# LOAD AND CHUNK DIRECTORY
# =========================================================

def load_and_chunk_md_dir(directory_path: str, category: str):

    docs = []

    if not os.path.exists(directory_path):
        print(f"⚠️ Directory not found: {directory_path}")
        return docs

    for filename in os.listdir(directory_path):

        if not filename.endswith(".md"):
            continue

        filepath = os.path.join(directory_path, filename)

        with open(filepath, "r", encoding="utf-8") as f:

            content = f.read()

            # clean text
            content = re.sub(r'\n{3,}', '\n\n', content).strip()

            # ---------------------------------------------------------
            # POLICY
            # ---------------------------------------------------------

            if category == "policy":

                splitter = LawTextSplitter(
                    chunk_size=900,
                    chunk_overlap=150
                )

                chunk_texts = splitter.split_text(content)

                for text in chunk_texts:

                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": filename,
                                "category": category
                            }
                        )
                    )

            # ---------------------------------------------------------
            # THEORY / MARKET
            # ---------------------------------------------------------

            else:

                splitter = StructuredMarkdownSplitter(
                    chunk_size=1100,
                    chunk_overlap=150
                )

                chunks = splitter.split_document(content)

                for chunk in chunks:

                    metadata = chunk.metadata

                    metadata["source"] = filename
                    metadata["category"] = category

                    docs.append(
                        Document(
                            page_content=chunk.page_content,
                            metadata=metadata
                        )
                    )

    return docs


# =========================================================
# LOAD AND CHUNK SINGLE FILE
# =========================================================

def load_and_chunk_single_file(filepath: str, category: str):

    docs = []

    if not os.path.exists(filepath):
        print(f"⚠️ File not found: {filepath}")
        return docs

    filename = os.path.basename(filepath)

    with open(filepath, "r", encoding="utf-8") as f:

        content = f.read()

        content = re.sub(r'\n{3,}', '\n\n', content).strip()

        if category.lower() == "policy":

            splitter = LawTextSplitter(
                chunk_size=900,
                chunk_overlap=150
            )

            chunk_texts = splitter.split_text(content)

            for text in chunk_texts:

                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "category": category
                        }
                    )
                )

        else:

            splitter = StructuredMarkdownSplitter(
                chunk_size=1100,
                chunk_overlap=150
            )

            chunks = splitter.split_document(content)

            for chunk in chunks:

                metadata = chunk.metadata or {}

                metadata["source"] = filename
                metadata["category"] = category

                docs.append(
                    Document(
                        page_content=chunk.page_content,
                        metadata=metadata
                    )
                )

    return docs