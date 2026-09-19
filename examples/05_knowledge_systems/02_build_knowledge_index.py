"""
Build a persistent semantic index from source documents.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 768
MAX_CHUNK_CHARS = 800

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
INDEX_PATH = BASE_DIR / "data" / "index" / "knowledge_index.json"


def discover_documents(documents_dir: Path) -> list[Path]:
    """Return Markdown source documents in deterministic order."""
    return sorted(documents_dir.glob("*.md"))


def load_document(document_path: Path) -> str:
    """Load a UTF-8 source document as text."""
    return document_path.read_text(encoding="utf-8")


def split_into_paragraphs(text: str) -> list[str]:
    """Split document text into non-empty paragraphs."""
    return [paragraph.strip() for paragraph in text.split("\n\n") if paragraph.strip()]


def chunk_paragraphs(
    paragraphs: list[str],
    max_chars: int,
) -> list[str]:
    """Combine paragraphs into chunks around a target character size."""
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        candidate = f"{current_chunk}\n\n{paragraph}" if current_chunk else paragraph

        if len(candidate) <= max_chars:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk)

            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def create_chunk_records(
    document_path: Path,
    chunks: list[str],
) -> list[dict]:
    """Create chunk records with source metadata."""
    records = []

    for index, chunk in enumerate(chunks, start=1):
        records.append(
            {
                "chunk_id": f"{document_path.stem}_{index:04d}",
                "source": document_path.name,
                "chunk_index": index,
                "text": chunk,
            }
        )

    return records


def create_client() -> genai.Client:
    """Create a Gemini client from the configured API key."""
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    return genai.Client(api_key=api_key)


def embed_text(
    client: genai.Client,
    text: str,
) -> list[float]:
    """Generate a fixed-dimensional embedding for text."""
    result = client.models.embed_content(
        model=MODEL_NAME,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
        ),
    )

    if not result.embeddings:
        raise RuntimeError("Embedding API returned no embeddings.")

    return result.embeddings[0].values


def embed_chunk_records(
    client: genai.Client,
    records: list[dict],
) -> None:
    """Attach an embedding vector to each chunk record."""
    for record in records:
        record["embedding"] = embed_text(
            client,
            record["text"],
        )


def save_index(
    records: list[dict],
    index_path: Path,
) -> None:
    """Persist chunk records and embeddings as a JSON index."""
    index_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with index_path.open("w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            indent=2,
        )


def load_index(index_path: Path) -> list[dict]:
    """Load persisted chunk records from a JSON index."""
    with index_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_index(records: list[dict]) -> None:
    """Validate persisted index structure and embedding dimensions."""
    if not records:
        raise ValueError("Knowledge index contains no records.")

    required_fields = {
        "chunk_id",
        "source",
        "chunk_index",
        "text",
        "embedding",
    }

    for record in records:
        missing_fields = required_fields - set(record)

        if missing_fields:
            raise ValueError(
                f"{record.get('chunk_id', '<unknown>')} "
                f"is missing fields: {sorted(missing_fields)}"
            )

        if not record["text"].strip():
            raise ValueError(f"{record['chunk_id']} contains empty text.")

        if len(record["embedding"]) != EMBEDDING_DIM:
            raise ValueError(
                f"{record['chunk_id']} has embedding dimension "
                f"{len(record['embedding'])}, "
                f"expected {EMBEDDING_DIM}."
            )


def main() -> None:
    """Build, persist, and validate the knowledge index."""
    documents = discover_documents(DOCUMENTS_DIR)

    if not documents:
        raise RuntimeError(f"No Markdown documents found in {DOCUMENTS_DIR}.")

    all_records = []

    for document in documents:
        text = load_document(document)
        paragraphs = split_into_paragraphs(text)
        chunks = chunk_paragraphs(
            paragraphs,
            MAX_CHUNK_CHARS,
        )
        records = create_chunk_records(
            document,
            chunks,
        )

        all_records.extend(records)

    client = create_client()

    embed_chunk_records(
        client,
        all_records,
    )

    save_index(
        all_records,
        INDEX_PATH,
    )

    loaded_records = load_index(INDEX_PATH)
    validate_index(loaded_records)

    print(f"Documents indexed: {len(documents)}")
    print(f"Chunk records: {len(loaded_records)}")
    print(f"Embedding dimensions: {EMBEDDING_DIM}")
    print(f"Index path: {INDEX_PATH}")


if __name__ == "__main__":
    main()