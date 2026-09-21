"""Document-scoped retrieval-augmented generation.

This example builds on the persisted multi-document knowledge index created
earlier in this section.

The new concept introduced here is document-scoped retrieval.

The source documents and persisted index are read-only during query time.
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

EMBEDDING_MODEL_NAME = "gemini-embedding-2"
GENERATION_MODEL_NAME = "gemini-3.1-flash-lite"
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

        if not isinstance(record["source"], str) or not record["source"].strip():
            raise ValueError(
                f"Source for index record at position {position} must be "
                "a non-empty string."
            )

        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(
                f"Text for {record['chunk_id']} must be a non-empty string."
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


def get_available_documents(index: list[dict]) -> list[str]:
    """Return the unique document sources available in the index."""

    documents = sorted({record["source"] for record in index})
    return documents


def select_document(documents: list[str]) -> str:
    """Ask the user to select one available document."""

    if not documents:
        raise ValueError("No documents are available for selection.")

    print("\nSelect a document:")

    for i, document in enumerate(documents, start=1):
        print(f"{i}. {document}")

    choice = input("\nEnter document number: ").strip()

    if not choice.isdigit():
        raise ValueError("Document selection must be a number.")

    document_number = int(choice)

    if document_number < 1 or document_number > len(documents):
        raise ValueError("Selected document number is out of range.")

    return documents[document_number - 1]


def get_document_chunks(
    index: list[dict],
    selected_document: str,
) -> list[dict]:
    """Return only chunks belonging to the selected document."""

    document_chunks = [
        record for record in index if record["source"] == selected_document
    ]

    if not document_chunks:
        raise ValueError(f"No chunks found for document: {selected_document}")

    return document_chunks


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
        model=EMBEDDING_MODEL_NAME,
        contents=query,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
        ),
    )

    if not response.embeddings or response.embeddings[0].values is None:
        raise RuntimeError("Gemini returned no query embedding.")

    embedding = list(response.embeddings[0].values)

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
    query_embedding: list[float],
    document_chunks: list[dict],
    top_k: int,
) -> list[dict]:
    """Rank chunks from the selected document by semantic similarity."""

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not document_chunks:
        raise ValueError("Document chunks must not be empty.")

    scored_chunks = []

    for record in document_chunks:
        score = cosine_similarity(
            query_embedding,
            record["embedding"],
        )

        scored_chunks.append(
            {
                **record,
                "score": score,
            }
        )

    scored_chunks.sort(
        key=lambda record: record["score"],
        reverse=True,
    )

    return scored_chunks[:top_k]


def build_context(results: list[dict]) -> str:
    """Build grounded context from retrieved document chunks."""

    if not results:
        raise ValueError("Retrieved results must not be empty.")

    context_parts = []

    for record in results:
        context_parts.append(
            f"[Source: {record['source']} | "
            f"Chunk: {record['chunk_index']}]\n"
            f"{record['text']}"
        )

    return "\n\n".join(context_parts)


def build_grounded_prompt(
    query: str,
    selected_document: str,
    context: str,
) -> str:
    """Build a prompt grounded only in the selected document."""

    if not query.strip():
        raise ValueError("Query must not be empty.")

    if not context.strip():
        raise ValueError("Context must not be empty.")

    return (
        f"Answer the question using only the provided context from "
        f'"{selected_document}".\n\n'
        "If the provided context does not contain enough information to "
        "answer the question, say that the selected document does not "
        "provide enough information.\n\n"
        "Do not answer from general knowledge or from other documents.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}"
    )


def generate_grounded_answer(
    client: genai.Client,
    prompt: str,
) -> str:
    """Generate an answer from the document-grounded prompt."""

    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")

    response = client.models.generate_content(
        model=GENERATION_MODEL_NAME,
        contents=prompt,
    )

    if not response.text:
        raise RuntimeError("Gemini returned no generated answer.")

    return response.text


def main() -> None:
    index = load_knowledge_index(INDEX_PATH)
    validate_knowledge_index(index)

    documents = get_available_documents(index)
    selected_document = select_document(documents)

    document_chunks = get_document_chunks(
        index,
        selected_document,
    )

    print(f"\nSelected document: {selected_document}")
    print(f"Available chunks: {len(document_chunks)}")

    client = create_client()

    query = input("\nQuestion: ").strip()

    embedding_start = time.perf_counter()

    query_embedding = embed_query(
        client,
        query,
    )

    embedding_seconds = time.perf_counter() - embedding_start

    retrieval_start = time.perf_counter()

    retrieved_chunks = retrieve_top_k(
        query_embedding,
        document_chunks,
        TOP_K,
    )

    retrieval_seconds = time.perf_counter() - retrieval_start

    print("\nRetrieved chunks:")

    for record in retrieved_chunks:
        print(
            f"- {record['chunk_id']} | {record['source']} | score={record['score']:.4f}"
        )

    context = build_context(retrieved_chunks)

    prompt = build_grounded_prompt(
        query,
        selected_document,
        context,
    )

    generation_start = time.perf_counter()

    answer = generate_grounded_answer(
        client,
        prompt,
    )

    generation_seconds = time.perf_counter() - generation_start

    print("\nAnswer:")
    print(answer)

    print("\nTiming:")
    print(f"- Query embedding: {embedding_seconds:.2f}s")
    print(f"- Python retrieval: {retrieval_seconds:.4f}s")
    print(f"- Answer generation: {generation_seconds:.2f}s")


if __name__ == "__main__":
    main()