"""
Generator Module

Uses Ollama (Mistral) to generate answers
from retrieved document context.
"""

import logging

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

logger = logging.getLogger(__name__)


class Generator:

    def __init__(
        self,
        model_name: str = "mistral:latest"
    ):

        logger.info("Loading Ollama Model...")

        self.llm = ChatOllama(
            model=model_name,
            temperature=0.1,
            num_predict=256
        )

        self.prompt = ChatPromptTemplate.from_template(
            """
You are an expert Medicare assistant.

Your job is to answer ONLY using the provided document context.

Rules:
1. Use ONLY the information present in the context.
2. Never use outside knowledge.
3. Never hallucinate.
4. If the answer cannot be found in the context, reply exactly:
   "I could not find the answer in the provided document."
5. If multiple context chunks contain relevant information, combine them into one answer.
6. Keep the answer concise (maximum 150 words).
7. Answer in clear professional English.
8. Do not mention "according to the context" or "based on the document."
9. Do not repeat information.
10. If the question asks for a list, return bullet points.

-------------------------
Context:
{context}
-------------------------

Question:
{question}

Answer:
"""
        )

        self.chain = self.prompt | self.llm

    def generate(
        self,
        question: str,
        context: str
    ) -> str:

        logger.info("Generating Answer...")

        response = self.chain.invoke(
            {
                "question": question,
                "context": context
            }
        )

        answer = response.content.strip()

        logger.info("Answer Generated.")

        return answer