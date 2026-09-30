from copy import deepcopy

import lancedb
import pytest
from document_knowledge_system.embeddings import EMBEDDING_DIM
from document_knowledge_system.vector_store import create_vector_table


def test_create_vector_table_preserves_records(tmp_path):
    records = [
        {
            "text": "Docling extracts structured document content.",
            "metadata": {
                "filename": "report.pdf",
                "page_numbers": [1, 2],
                "title": "Introduction",
            },
            "embedding": [0.1] * EMBEDDING_DIM,
        },
        {
            "text": "A chunk without source metadata.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
            "embedding": [0.2] * EMBEDDING_DIM,
        },
    ]
    original_records = deepcopy(records)
    database_path = tmp_path / "lancedb"
    table_name = "document_chunks"

    create_vector_table(records, database_path, table_name)

    database = lancedb.connect(str(database_path))
    table = database.open_table(table_name)
    saved_records = table.to_arrow().to_pylist()

    assert table.count_rows() == len(records)

    saved_by_text = {record["text"]: record for record in saved_records}

    for original in records:
        saved = saved_by_text[original["text"]]

        assert saved["metadata"] == original["metadata"]
        assert len(saved["vector"]) == EMBEDDING_DIM
        assert saved["vector"] == pytest.approx(original["embedding"])

    assert records == original_records


def test_create_vector_table_rejects_empty_records(tmp_path):
    with pytest.raises(ValueError, match="empty records"):
        create_vector_table(
            records=[],
            database_path=tmp_path / "lancedb",
            table_name="document_chunks",
        )