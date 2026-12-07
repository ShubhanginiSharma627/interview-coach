"""Multi-source RAG setup combining job descriptions, company values, and tech specs."""

from typing import Dict

from rag.loader import load_job_description, split_documents
from rag.retriever import create_retriever, create_vector_store


def setup_multi_source_rag(sources: Dict[str, str], k: int = 5):
    """Setup a RAG retriever from multiple labeled document sources."""
    all_docs = []

    for source_type, path in sources.items():
        docs = load_job_description(path)
        for doc in docs:
            doc.metadata["source_type"] = source_type
        all_docs.extend(docs)

    chunks = split_documents(all_docs)
    vector_store = create_vector_store(chunks)

    return create_retriever(vector_store, k=k)
