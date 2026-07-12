"""
PDF Loader Module

Loads a PDF using PyMuPDF and extracts text page by page.
"""

import logging
from pathlib import Path
from typing import List, Dict

import fitz

logger = logging.getLogger(__name__)


class PDFLoader:
    """
    PDF Loader using PyMuPDF.
    """

    def __init__(self, pdf_path: str):

        self.pdf_path = Path(pdf_path)

        if not self.pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {self.pdf_path}"
            )

    @staticmethod
    def clean_text(text: str) -> str:
        """
        Remove unwanted spaces and blank lines.
        """

        lines = []

        for line in text.splitlines():

            line = line.strip()

            if line:
                lines.append(line)

        return "\n".join(lines)

    def load(self) -> List[Dict]:
        """
        Returns:

        [
            {
                "page":1,
                "text":"..."
            }
        ]
        """

        logger.info("Opening PDF...")

        document = fitz.open(self.pdf_path)

        pages = []

        logger.info(
            "Total Pages : %d",
            len(document)
        )

        for page_number in range(len(document)):

            page = document.load_page(page_number)

            text = page.get_text("text")

            text = self.clean_text(text)

            if not text:
                continue

            pages.append(
                {
                    "page": page_number + 1,
                    "text": text
                }
            )

        document.close()

        logger.info(
            "Extracted %d pages",
            len(pages)
        )

        return pages