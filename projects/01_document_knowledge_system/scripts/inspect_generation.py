import os
from pathlib import Path

import lancedb
from document_knowledge_system.generation import generate_answer
from document_knowledge_system.grounding import format_context
from document_knowledge_system.retrieval import retrieve_chunks
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data/lancedb"
TABLE_NAME = "document_chunks"

QUESTION = (
    "How does Docling extract tables from PDF documents, "
    "and what is the capital of India?"
)
TOP_K = 3


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    database = lancedb.connect(str(DATABASE_PATH))
    table = database.open_table(TABLE_NAME)

    with genai.Client(api_key=api_key) as client:
        results = retrieve_chunks(
            client,
            table,
            QUESTION,
            top_k=TOP_K,
        )

        context = format_context(results)

        print(f"Question: {QUESTION}")
        print("\n--- Retrieved context ---")
        print(context)

        print("\n--- Generating answer ---")
        answer = generate_answer(
            client,
            QUESTION,
            context,
        )

    print("\n--- Answer ---")
    print(answer)


if __name__ == "__main__":
    main()