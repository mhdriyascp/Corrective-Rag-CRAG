"""Expose the basic RAG notebook's FAISS index to other Python callers.

Notebook 1 defines its own helper. This standalone version resolves the saved
index relative to the module, so callers can start in another directory.
"""

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import OllamaEmbeddings


def get_retriever(store: FAISS | None = None) -> VectorStoreRetriever:
    """Return a similarity retriever for an existing or saved vector store.

    Passing a store preserves its embedding client. The disk fallback assumes
    the index was built with nomic-embed-text:latest. Pass a matching store
    explicitly if the notebook used a different embedding model.
    """
    if store is None:
        # The vector index needs its companion document store and ID mapping
        # to turn nearest-neighbor matches back into readable passages.
        directory = Path(__file__).resolve().parent / "vectore_store"
        if not all((directory / name).is_file() for name in ("index.faiss", "index.pkl")):
            raise FileNotFoundError(
                "Run the PDF loading, splitting, indexing and save cells first."
            )
        # Only use trusted index files created by this notebook. FAISS loads pickle.
        store = FAISS.load_local(
            str(directory),
            OllamaEmbeddings(model="nomic-embed-text:latest"),
            allow_dangerous_deserialization=True,
        )
    # Each query returns up to four candidates. The graph handles relevance
    # grading separately, after retrieval.
    return store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
