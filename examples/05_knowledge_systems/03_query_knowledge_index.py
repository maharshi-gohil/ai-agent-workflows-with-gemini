"""
Query a Persisted Knowledge Index

Load a previously built knowledge index and retrieve relevant chunks
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 768
TOP_K = 3

INDEX_PATH = Path(__file__).parent / "data" / "index" / "knowledge_index.json"


def load_knowledge_index(index_path: Path) -> list[dict]:
    """Load chunk records from an existing persisted knowledge index."""

    if not index_path.is_file():
        raise FileNotFoundError(
            f"Knowledge index not found: {index_path}\n"
            "Build the index before running retrieval."
        )

    with index_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise TypeError("Knowledge index must contain a list of chunk records.")

    if not records:
        raise ValueError("Knowledge index is empty.")

    return records


def validate_knowledge_index(records: list[dict]) -> None:
    """Validate that persisted chunk records are compatible with retrieval."""

    required_fields = {
        "chunk_id",
        "source",
        "chunk_index",
        "text",
        "embedding",
    }

    for position, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(
                f"Index record at position {position} must be a dictionary."
            )

        missing_fields = required_fields - record.keys()

        if missing_fields:
            raise ValueError(
                f"Index record at position {position} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        embedding = record["embedding"]

        if not isinstance(embedding, list):
            raise TypeError(f"Embedding for {record['chunk_id']} must be a list.")

        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding for {record['chunk_id']} has "
                f"{len(embedding)} dimensions; "
                f"expected {EMBEDDING_DIM}."
            )


def create_client() -> genai.Client:
    """Create a Gemini client using the API key from the environment."""

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

    return genai.Client(api_key=api_key)


def embed_query(
    client: genai.Client,
    query: str,
) -> list[float]:
    """Embed a query for comparison with stored chunk embeddings."""

    if not query.strip():
        raise ValueError("Query must not be empty.")

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=query,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
        ),
    )

    embedding = response.embeddings[0].values

    if len(embedding) != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM} embedding dimensions, received {len(embedding)}."
        )

    return embedding


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """Compute cosine similarity between two embedding vectors."""

    if len(vector_a) != len(vector_b):
        raise ValueError("Embedding vectors must have the same dimensions.")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    magnitude_a = sum(value * value for value in vector_a) ** 0.5

    magnitude_b = sum(value * value for value in vector_b) ** 0.5

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cosine similarity is undefined for a zero-length vector.")

    return dot_product / (magnitude_a * magnitude_b)


def retrieve_top_k(
    records: list[dict],
    query_embedding: list[float],
    top_k: int,
) -> list[dict]:
    """Rank indexed chunks by similarity and return the top matches."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    scored_records = []

    for record in records:
        score = cosine_similarity(
            query_embedding,
            record["embedding"],
        )

        scored_records.append(
            {
                "chunk_id": record["chunk_id"],
                "source": record["source"],
                "chunk_index": record["chunk_index"],
                "text": record["text"],
                "score": score,
            }
        )

    scored_records.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return scored_records[:top_k]


def main() -> None:
    """Run interactive semantic retrieval against the persisted index."""

    records = load_knowledge_index(INDEX_PATH)
    validate_knowledge_index(records)

    client = create_client()

    print(f"Loaded {len(records)} chunk records.")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Query: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            print("Query must not be empty.\n")
            continue

        query_embedding = embed_query(
            client,
            query,
        )

        results = retrieve_top_k(
            records,
            query_embedding,
            TOP_K,
        )

        print()

        for rank, result in enumerate(results, start=1):
            print(f"Rank {rank} | {result['chunk_id']} | score={result['score']:.4f}")
            print(result["text"])
            print()


if __name__ == "__main__":
    main()