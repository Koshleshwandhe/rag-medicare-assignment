"""
FastAPI Application

Run:
    uvicorn main:app --reload
"""

import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.generator import Generator
from app.retriever import Retriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Medicare RAG API",
    version="1.0.0"
)


class QueryRequest(BaseModel):
    question: str


retriever = Retriever()
generator = Generator()


@app.get("/")
def home():

    return {
        "message": "Medicare RAG API is running."
    }


@app.post("/query")
def query(request: QueryRequest):

    try:

        result = retriever.retrieve(
            request.question
        )

        answer = generator.generate(

            request.question,

            result["context"]

        )

        if len(result["documents"]) == 0:

            raise HTTPException(
                status_code=404,
                detail="No relevant document found."
            )

        first_doc = result["documents"][0]

        return {
    "question": str(request.question),
    "answer": str(answer),
    "source_page": int(first_doc["page"]),
    "confidence_score": float(result["confidence_score"]),
    "chunk_size": int(first_doc["chunk_size"])
}

    except Exception as e:

        logger.exception(e)

        raise HTTPException(

            status_code=500,

            detail=str(e)

        )