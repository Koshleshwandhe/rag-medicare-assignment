"""
Embedding Model

Uses:
    BAAI/bge-base-en-v1.5
"""

import logging
import torch

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingModel:

    MODEL_NAME = "BAAI/bge-base-en-v1.5"

    def __init__(self):

        self.device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        logger.info(
            "Loading Embedding Model..."
        )

        logger.info(
            "Device : %s",
            self.device
        )

        self.model = HuggingFaceEmbeddings(

            model_name=self.MODEL_NAME,

            model_kwargs={
                "device": self.device
            },

            encode_kwargs={
                "normalize_embeddings": True
            }

        )

        logger.info(
            "Embedding Model Loaded."
        )

    def get_model(self):

        return self.model

    def embed_query(
        self,
        query: str
    ):

        return self.model.embed_query(
            query
        )

    def embed_documents(
        self,
        docs
    ):

        return self.model.embed_documents(
            docs
        )