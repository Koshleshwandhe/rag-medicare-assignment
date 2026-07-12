"""
Application Configuration

This file contains all project-level configuration.
Modify values here instead of changing multiple files.
"""

from pathlib import Path


# ==========================================================
# Project Directories
# ==========================================================

# Project Root
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Directory
DATA_DIR = BASE_DIR / "data"

# PDF Path
PDF_PATH = DATA_DIR / "medicare.pdf"

# FAISS Vector DB Directory
VECTOR_DB_PATH = BASE_DIR / "vector_db"

# ==========================================================
# Embedding Model
# ==========================================================

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

# ==========================================================
# LLM Configuration
# ==========================================================

OLLAMA_MODEL = "mistral:latest"

# ==========================================================
# Retrieval Configuration
# ==========================================================

TOP_K = 3

# ==========================================================
# Dynamic Chunking Configuration
# ==========================================================

MIN_CHUNK_SIZE = 180

MAX_CHUNK_SIZE = 350

CHUNK_OVERLAP_PERCENTAGE = 0.15

# ==========================================================
# API Configuration
# ==========================================================

API_TITLE = "Medicare RAG API"

API_VERSION = "1.0.0"

API_DESCRIPTION = (
    "Retrieval-Augmented Generation API for Medicare PDF."
)