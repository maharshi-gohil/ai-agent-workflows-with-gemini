import os
from pathlib import Path

from document_knowledge_system.embeddings import (
    MODEL_NAME,
    embed_records,
)
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    records = [
        {
            "text": "Embeddings represent text as numerical vectors.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": "Embeddings",
            },
        }
    ]

    with genai.Client(api_key=api_key) as client:
        embedded_records = embed_records(client, records)

    first_record = embedded_records[0]

    print(f"Model: {MODEL_NAME}")
    print(f"Embedded records: {len(embedded_records)}")
    print(f"Text: {first_record['text']}")
    print(f"Metadata: {first_record['metadata']}")
    print(f"Dimensions: {len(first_record['embedding'])}")
    print(f"First five values: {first_record['embedding'][:5]}")


if __name__ == "__main__":
    main()