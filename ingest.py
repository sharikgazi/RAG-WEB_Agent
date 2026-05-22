import os
from pathlib import Path
from typing import List, Dict, Optional

from pypdf import PdfReader
from docx import Document

from config import EMBEDDING_MODEL, client


# =========================
# PDF Loader
# Assessment need: PDF support
# =========================

"""This module handles document ingestion, chunking, embeddings, and vector storage for RAG."""

def load_pdf(file_path: str) -> str:
    text = ""

    reader = PdfReader(file_path)

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


# =========================
# DOCX Loader
# Assessment need: DOCX support
# =========================
def load_docx(file_path: str) -> str:
    doc = Document(file_path)

    text = []
    for para in doc.paragraphs:
        text.append(para.text)

    return "\n".join(text)


# =========================
# TXT Loader
# Assessment need: TXT support
# =========================
def load_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# =========================
# Smart Loader
# (Mera solution)
# extension detect
# =========================
def load_document(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        return load_pdf(file_path)

    elif ext == ".docx":
        return load_docx(file_path)

    elif ext == ".txt":
        return load_txt(file_path)

    else:
        raise ValueError(f"Unsupported file type: {ext}")


# =========================
# Chunking
# Existing code concept:
# static chunking
# Mera solution:
# simple overlap chunking
# =========================
def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> List[str]:

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


# =========================
# Embeddings
# Existing code:
# vector + embedding concept
# Mera solution:
# text-embedding-3-small
# =========================
def create_embeddings(chunks: List[str]) -> List[List[float]]:
    vectors = []

    for chunk in chunks:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=chunk
        )

        vectors.append(response.data[0].embedding)

    return vectors


# =========================
# Store vectors
# अभी simple in-memory
# (Mera solution)
# Later FAISS/Chroma
# =========================
def store_vectors(
    chunks: List[str],
    embeddings: List[List[float]],
    source: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> List[Dict]:
    vector_store = []

    for index, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        vector_store.append({
            "text": chunk,
            "embedding": emb,
            "source": source or "unknown",
            "doc_id": doc_id or "corpus",
            "chunk_index": index,
        })

    return vector_store


def ingest_pipeline(
    file_path: str,
    doc_id: Optional[str] = None,
) -> List[Dict]:
    path = Path(file_path)
    text = load_document(file_path)
    chunks = chunk_text(text)
    embeddings = create_embeddings(chunks)
    return store_vectors(
        chunks,
        embeddings,
        source=path.name,
        doc_id=doc_id or path.stem,
    )