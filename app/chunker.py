"""
Dynamic Chunking Module

Creates dynamic chunks based on average page length.
"""

import logging
from statistics import mean
from typing import Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class DynamicChunker:

    def __init__(self):

        self.min_chunk = 300
        self.max_chunk = 800

        self.overlap_ratio = 0.20

    def calculate_chunk_size(
        self,
        pages: List[Dict]
    ) -> int:

        lengths = [
            len(page["text"])
            for page in pages
        ]

        if not lengths:
            return 500

        avg = mean(lengths)

        logger.info(
            "Average Page Length : %.2f",
            avg
        )

        if avg < 1200:
            chunk = 350

        elif avg < 2200:
            chunk = 500

        elif avg < 3500:
            chunk = 650

        else:
            chunk = 800

        return max(
            self.min_chunk,
            min(chunk, self.max_chunk)
        )

    def split_documents(
        self,
        pages: List[Dict]
    ):

        chunk_size = self.calculate_chunk_size(
            pages
        )

        overlap = int(
            chunk_size * self.overlap_ratio
        )

        logger.info(
            "Chunk Size : %d",
            chunk_size
        )

        logger.info(
            "Chunk Overlap : %d",
            overlap
        )

        splitter = RecursiveCharacterTextSplitter(

            chunk_size=chunk_size,

            chunk_overlap=overlap,

            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

        documents = []

        total_chunks = 0

        for page in pages:

            splits = splitter.split_text(
                page["text"]
            )

            for idx, chunk in enumerate(splits):

                documents.append(

                    Document(

                        page_content=chunk,

                        metadata={

                            "page": page["page"],

                            "chunk_id": idx,

                            "chunk_size": chunk_size

                        }

                    )

                )

                total_chunks += 1

        logger.info(
            "Total Chunks : %d",
            total_chunks
        )

        return documents, chunk_size