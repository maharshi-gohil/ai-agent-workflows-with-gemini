import argparse
import os
import sys
from pathlib import Path

import lancedb
from document_knowledge_system.qa import answer_question
from dotenv import load_dotenv
from google import genai
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data/lancedb"
TABLE_NAME = "document_chunks"
TOP_K = 3


def main():
    parser = argparse.ArgumentParser(
        description="Ask one question about the indexed document."
    )
    parser.add_argument(
        "question",
        help="The question to answer, enclosed in quotes.",
    )
    args = parser.parse_args()

    question = args.question.strip()
    if not question:
        parser.error("Question must not be empty or whitespace-only.")

    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError("GEMINI_API_KEY is not set.")

    if not DATABASE_PATH.is_dir():
        raise FileNotFoundError(f"Existing database not found: {DATABASE_PATH}")

    database = lancedb.connect(str(DATABASE_PATH))
    table = database.open_table(TABLE_NAME)

    try:
        with genai.Client(api_key=api_key) as client:
            result = answer_question(
                client,
                table,
                question,
                top_k=TOP_K,
            )
    except errors.ServerError as error:
        if error.code != 503:
            raise

        print(
            "Gemini service is temporarily unavailable (503). Please try again later.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None

    print(f"Question: {question}")

    print("\n--- Answer ---")
    print(result["answer"])

    print("\n--- Retrieved sources ---")

    for source_number, source in enumerate(result["sources"], start=1):
        metadata = source.get("metadata") or {}

        print(f"\n[{source_number}]")
        print(f"Filename: {metadata.get('filename')}")
        print(f"Pages: {metadata.get('page_numbers')}")
        print(f"Heading: {metadata.get('title')}")
        print(f"Distance: {source['_distance']:.4f}")
        print(f"Text:\n{source['text']}")


if __name__ == "__main__":
    main()