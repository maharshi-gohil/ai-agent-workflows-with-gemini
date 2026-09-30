import json

import pytest
from document_knowledge_system.embedding_io import (
    load_embedded_records,
    save_embedded_records,
)
from document_knowledge_system.embeddings import EMBEDDING_DIM, MODEL_NAME


def test_save_and_load_embedded_records(tmp_path):
    records = [
        {
            "text": "Embeddings represent meaning. उदाहरण",
            "metadata": {
                "filename": "example.pdf",
                "page_numbers": [1, 2],
                "title": "Introduction",
            },
            "embedding": [0.1] * EMBEDDING_DIM,
        },
        {
            "text": "Second chunk.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
            "embedding": [0.2] * EMBEDDING_DIM,
        },
    ]

    output_path = tmp_path / "index" / "embedded_records.json"

    save_embedded_records(records, output_path)
    loaded_records = load_embedded_records(output_path)

    assert loaded_records == records

    with output_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    assert saved_data["embedding_model"] == MODEL_NAME
    assert saved_data["embedding_dim"] == EMBEDDING_DIM


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("embedding_model", "another-model", "Saved embedding model"),
        ("embedding_dim", EMBEDDING_DIM + 1, "Saved embedding dimension"),
    ],
)
def test_load_rejects_incompatible_model_info(tmp_path, field, value, message):
    output_path = tmp_path / "embedded_records.json"
    save_embedded_records([], output_path)

    with output_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    data[field] = value

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(data, file)

    with pytest.raises(ValueError, match=message):
        load_embedded_records(output_path)


@pytest.mark.parametrize(
    ("embedding", "message"),
    [
        ([0.1] * (EMBEDDING_DIM - 1), "must contain an embedding"),
        (["invalid"] * EMBEDDING_DIM, "embedding values must be numbers"),
        ([True] * EMBEDDING_DIM, "embedding values must be numbers"),
    ],
)
def test_load_rejects_invalid_embeddings(tmp_path, embedding, message):
    records = [
        {
            "text": "Example chunk.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
            "embedding": embedding,
        }
    ]
    output_path = tmp_path / "embedded_records.json"
    save_embedded_records(records, output_path)

    with pytest.raises(ValueError, match=message):
        load_embedded_records(output_path)