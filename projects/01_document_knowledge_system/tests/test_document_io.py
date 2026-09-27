from docling_core.types.doc import DoclingDocument
from document_knowledge_system.document_io import (
    load_document,
    save_document,
)


def test_save_and_load_document(tmp_path):
    document = DoclingDocument(name="test_document")

    document_path = tmp_path / "document.json"

    save_document(document, document_path)
    loaded_document = load_document(document_path)

    assert loaded_document.name == "test_document"