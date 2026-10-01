import os
from pathlib import Path

import lancedb
from document_knowledge_system.qa import answer_question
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

    print(f"Question: {QUESTION}")

    with genai.Client(api_key=api_key) as client:
        result = answer_question(
            client,
            table,
            QUESTION,
            top_k=TOP_K,
        )

    print("\n--- Answer ---")
    print(result["answer"])

    print("\n--- Retrieved sources ---")

    for source_number, source in enumerate(result["sources"], start=1):
        metadata = source.get("metadata") or {}

        filename = metadata.get("filename") or "Not provided"
        heading = metadata.get("title") or "Not provided"
        page_numbers = metadata.get("page_numbers")

        pages = (
            ", ".join(str(page) for page in page_numbers)
            if page_numbers
            else "Not provided"
        )

        print(f"\n[{source_number}]")
        print(f"Filename: {filename}")
        print(f"Pages: {pages}")
        print(f"Heading: {heading}")
        print(f"Distance: {source['_distance']}")
        print(f"Text:\n{source['text']}")


if __name__ == "__main__":
    main()