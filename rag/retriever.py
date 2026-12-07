"""Vector store and retriever utilities using Gemini embeddings and Chroma."""

from typing import List, Optional

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings


def _get_embeddings(model: str = "models/gemini-embedding-001"):
    """Create the Gemini embeddings client."""
    return GoogleGenerativeAIEmbeddings(model=model)


def create_vector_store(
    documents: List[Document],
    persist_directory: Optional[str] = None,
    embedding_model: str = "models/gemini-embedding-001",
):
    """Create a Chroma vector store from documents."""
    embeddings = _get_embeddings(model=embedding_model)

    if persist_directory:
        return Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=persist_directory,
        )

    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )


def load_vector_store(
    persist_directory: str,
    embedding_model: str = "models/gemini-embedding-001",
):
    """Load an existing Chroma vector store from disk."""
    embeddings = _get_embeddings(model=embedding_model)
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def create_retriever(vector_store, k: int = 4):
    """Create a similarity retriever from a vector store."""
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
