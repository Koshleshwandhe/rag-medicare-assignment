"""
FAISS Vector Store

Handles creation, persistence, loading and retrieval.
"""

import logging
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class VectorStore:

    def __init__(
        self,
        embeddings,
        db_path: str = "vector_db"
    ):

        self.embeddings = embeddings

        self.db_path = Path(db_path)

        self.db_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.vector_db = None

    def create(
        self,
        documents: List[Document]
    ):

        logger.info("Creating FAISS Index...")

        self.vector_db = FAISS.from_documents(
            documents,
            self.embeddings
        )

        logger.info("FAISS Index Created.")

    def save(self):

        if self.vector_db is None:
            raise ValueError(
                "Vector Store not initialized."
            )

        self.vector_db.save_local(
            str(self.db_path)
        )

        logger.info("Vector Store Saved.")

    def load(self):

        logger.info("Loading Vector Store...")

        self.vector_db = FAISS.load_local(
            folder_path=str(self.db_path),
            embeddings=self.embeddings,
            allow_dangerous_deserialization=True
        )

        logger.info("Vector Store Loaded.")

    def exists(self):

        return (
            self.db_path / "index.faiss"
        ).exists()

    def similarity_search(
        self,
        query: str,
        k: int = 4
    ):

        return self.vector_db.similarity_search(
            query=query,
            k=k
        )

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4
    ):

        return self.vector_db.similarity_search_with_score(
            query=query,
            k=k
        )

    def mmr_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 10
    ):
        """
        Maximum Marginal Relevance Search

        Retrieves relevant AND diverse chunks.
        """

        return self.vector_db.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k
        )

    def as_retriever(
        self,
        k: int = 4
    ):

        return self.vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": k,
                "fetch_k": 10
            }
        )