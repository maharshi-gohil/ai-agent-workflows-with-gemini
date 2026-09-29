import os
from pathlib import Path

from document_knowledge_system.embeddings import MODEL_NAME, embed_text
from dotenv import load_dotenv
from google import genai

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    text = "Embeddings represent text as numerical vectors."
    embedding_input = f"title: Embeddings | text: {text}"

    with genai.Client(api_key=api_key) as client:
        vector = embed_text(client, embedding_input)

    print(f"Model: {MODEL_NAME}")
    print(f"Input: {embedding_input}")
    print(f"Dimensions: {len(vector)}")
    print(f"First five values: {vector[:5]}")


if __name__ == "__main__":
    main()