"""Document loading and chunking utilities for interview RAG."""

import io
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from langchain_community.document_loaders import (
    DirectoryLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - LangChain < 1.0 fallback
    from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_job_description(file_path: str):
    """Load a single job description file."""
    path = Path(file_path)

    if path.suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif path.suffix == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        loader = TextLoader(file_path)

    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = path.name
        doc.metadata["type"] = "job_description"

    return documents


def load_all_documents(directory: str):
    """Load all text documents from a directory."""
    loader = DirectoryLoader(
        directory,
        glob="**/*.txt",
        loader_cls=TextLoader,
    )
    return loader.load()


def load_resume(file_path: str):
    """Load a candidate resume from PDF, DOCX, or TXT."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(file_path)
    elif suffix == ".docx":
        loader = Docx2txtLoader(file_path)
    else:
        loader = TextLoader(file_path)

    documents = loader.load()
    for doc in documents:
        doc.metadata["source"] = path.name
        doc.metadata["type"] = "resume"
    return documents


def load_resume_bytes(file_bytes: bytes, filename: str = "resume.pdf"):
    """Parse an uploaded resume (PDF, DOCX, or text) from raw bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        documents = []
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": idx + 1,
                            "type": "resume",
                        },
                    )
                )
        return documents

    if suffix == ".docx":
        import docx2txt

        text = (docx2txt.process(io.BytesIO(file_bytes)) or "").strip()
        return (
            [
                Document(
                    page_content=text,
                    metadata={"source": filename, "type": "resume"},
                )
            ]
            if text
            else []
        )

    text = file_bytes.decode("utf-8", errors="replace")
    return [
        Document(
            page_content=text,
            metadata={"source": filename, "type": "resume"},
        )
    ]


def create_docs_from_text(text: str, source: str = "pasted_job_description"):
    """Create Document objects from raw job description text."""
    return [
        Document(
            page_content=text,
            metadata={"source": source, "type": "job_description"},
        )
    ]


def split_documents(documents, chunk_size: int = 500, chunk_overlap: int = 50):
    """Split documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
