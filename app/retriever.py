"""
Retriever Module

Uses FAISS + MMR (Maximum Marginal Relevance)
to retrieve diverse and relevant document chunks.
"""

import logging

from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)


class Retriever:

    def __init__(
        self,
        db_path: str = "vector_db"
    ):

        embeddings = EmbeddingModel().get_model()

        self.store = VectorStore(
            embeddings=embeddings,
            db_path=db_path
        )

        if not self.store.exists():
            raise FileNotFoundError(
                "Vector Database not found. Run ingest.py first."
            )

        self.store.load()

    @staticmethod
    def calculate_confidence(score: float):

        score = float(score)

        confidence = 1.0 / (1.0 + score)

        return round(confidence, 4)

    def retrieve(
        self,
        query: str,
        k: int = 4
    ):

        logger.info("Searching using MMR...")

        # -----------------------------
        # 1. Get diverse documents
        # -----------------------------
        documents = self.store.mmr_search(
            query=query,
            k=k,
            fetch_k=10
        )

        # -----------------------------
        # 2. Get similarity scores
        # -----------------------------
        scored_docs = self.store.similarity_search_with_score(
            query=query,
            k=k
        )

        if not documents:

            return {
                "context": "",
                "documents": [],
                "confidence_score": 0.0
            }

        context = []

        retrieved_docs = []

        confidence_scores = []

        for doc in documents:

            context.append(
                doc.page_content
            )

            retrieved_docs.append(
                {
                    "page": int(doc.metadata["page"]),
                    "chunk_id": int(doc.metadata["chunk_id"]),
                    "chunk_size": int(doc.metadata["chunk_size"]),
                    "content": doc.page_content
                }
            )

        # Average confidence from similarity search

        for _, distance in scored_docs:

            confidence_scores.append(
                self.calculate_confidence(
                    distance
                )
            )

        avg_confidence = round(
            sum(confidence_scores) / len(confidence_scores),
            4
        )

        logger.info(
            "Retrieved %d MMR chunks",
            len(retrieved_docs)
        )

        return {

            "context": "\n\n".join(context),

            "documents": retrieved_docs,

            "confidence_score": float(avg_confidence)

        }