"""
Document Ingestion Pipeline

Run:
    python ingest.py
"""

import logging
from pathlib import Path

from app.pdf_loader import PDFLoader
from app.chunker import DynamicChunker
from app.embeddings import EmbeddingModel
from app.vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

PDF_PATH = "data/medicare.pdf"
VECTOR_DB = "vector_db"


def main():

    logger.info("=" * 60)
    logger.info("Starting Ingestion Pipeline")
    logger.info("=" * 60)

    # Load PDF
    loader = PDFLoader(PDF_PATH)
    pages = loader.load()

    logger.info(
        "Pages Loaded : %d",
        len(pages)
    )

    # Chunking
    chunker = DynamicChunker()

    documents, chunk_size = chunker.split_documents(
        pages
    )

    logger.info(
        "Chunks Created : %d",
        len(documents)
    )

    logger.info(
        "Chunk Size : %d",
        chunk_size
    )

    # Embeddings
    embeddings = EmbeddingModel().get_model()

    # Vector Store
    store = VectorStore(
        embeddings=embeddings,
        db_path=VECTOR_DB
    )

    store.create(documents)

    store.save()

    logger.info("=" * 60)
    logger.info("Vector Database Created Successfully")
    logger.info("=" * 60)

    print()

    print("======================================")

    print("Document Ingestion Completed")

    print("======================================")

    print(f"Pages      : {len(pages)}")

    print(f"Chunks     : {len(documents)}")

    print(f"Chunk Size : {chunk_size}")

    print(f"Database   : {VECTOR_DB}")

    print("======================================")

    print()


if __name__ == "__main__":
    main()