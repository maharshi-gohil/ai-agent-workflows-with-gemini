import json
from pathlib import Path

from document_knowledge_system.embeddings import EMBEDDING_DIM, MODEL_NAME


def save_embedded_records(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "embedding_model": MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "records": records,
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_embedded_records(input_path: Path) -> list[dict]:
    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise TypeError("Saved embedding data must be a dictionary.")

    if data.get("embedding_model") != MODEL_NAME:
        raise ValueError("Saved embedding model does not match MODEL_NAME.")

    if data.get("embedding_dim") != EMBEDDING_DIM:
        raise ValueError("Saved embedding dimension does not match EMBEDDING_DIM.")

    records = data.get("records")

    if not isinstance(records, list):
        raise TypeError("Saved records must be a list.")

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise TypeError(f"Record {index} must be a dictionary.")

        if not isinstance(record.get("text"), str):
            raise TypeError(f"Record {index} must contain text.")

        if not isinstance(record.get("metadata"), dict):
            raise TypeError(f"Record {index} must contain a metadata dictionary.")

        embedding = record.get("embedding")

        if not isinstance(embedding, list) or len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Record {index} must contain an embedding with {EMBEDDING_DIM} values."
            )

        if any(type(value) not in (int, float) for value in embedding):
            raise ValueError(f"Record {index} embedding values must be numbers.")

    return records