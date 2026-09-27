from pathlib import Path

from document_knowledge_system.chunking import chunk_document
from document_knowledge_system.document_io import load_document


def test_chunk_document_returns_chunks():
    document_path = Path(
        "data/processed/docling_technical_report.json"
    )

    document = load_document(document_path)
    chunks = chunk_document(document)

    assert len(chunks) > 0
    assert chunks[0].text