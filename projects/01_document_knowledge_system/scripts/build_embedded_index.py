import os
from pathlib import Path

from document_knowledge_system.chunking import chunk_document
from document_knowledge_system.document_io import load_document
from document_knowledge_system.embedding_io import (
    load_embedded_records,
    save_embedded_records,
)
from document_knowledge_system.embeddings import MODEL_NAME, embed_records
from document_knowledge_system.index_records import build_index_records
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCUMENT_PATH = PROJECT_ROOT / "data/processed/docling_technical_report.json"
OUTPUT_PATH = PROJECT_ROOT / "data/index/embedded_records.json"


def main():
    if OUTPUT_PATH.exists():
        print("Saved index already exists. Skipping embedding calls.")
    else:
        load_dotenv(PROJECT_ROOT / ".env")

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")

        document = load_document(DOCUMENT_PATH)
        chunks = chunk_document(document)
        records = build_index_records(chunks)

        print(f"Chunks: {len(chunks)}")
        print(f"Records: {len(records)}")

        if not records:
            raise ValueError("No records were produced for embedding.")

        print(f"Embedding {len(records)} records...")

        with genai.Client(api_key=api_key) as client:
            embedded_records = embed_records(client, records)
            save_embedded_records(embedded_records, OUTPUT_PATH)

        print(f"Saved embedded records to: {OUTPUT_PATH}")

    saved_records = load_embedded_records(OUTPUT_PATH)

    print(f"\nLoaded from: {OUTPUT_PATH}")
    print(f"Model: {MODEL_NAME}")
    print(f"Saved records: {len(saved_records)}")

    if saved_records:
        first_record = saved_records[0]

        print(f"First record text: {first_record['text'][:200]}")
        print(f"Metadata: {first_record['metadata']}")
        print(f"Dimensions: {len(first_record['embedding'])}")
        print(f"First five values: {first_record['embedding'][:5]}")


if __name__ == "__main__":
    main()