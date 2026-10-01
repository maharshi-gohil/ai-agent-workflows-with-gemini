import os
from pathlib import Path

import lancedb
from document_knowledge_system.grounding import format_context
from document_knowledge_system.retrieval import retrieve_chunks
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data/lancedb"
TABLE_NAME = "document_chunks"

QUESTION = "How does Docling extract tables from PDF documents?"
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

    print(f"Question: {QUESTION}")
    print(f"Retrieved chunks: {len(results)}")

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print(f"\n--- Rank {rank} ---")
        print(f"Cosine distance: {result['_distance']:.4f}")
        print(f"Filename: {metadata['filename']}")
        print(f"Pages: {metadata['page_numbers']}")
        print(f"Heading: {metadata['title']}")
        print(f"Text:\n{result['text']}")

    context = format_context(results)

    print("\n--- Formatted context ---")
    print(context)


if __name__ == "__main__":
    main()