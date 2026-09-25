from pathlib import Path

from docling.document_converter import DocumentConverter


def extract_document(document_path: Path):
    if not document_path.exists():
        raise FileNotFoundError(f"Document not found: {document_path}")

    converter = DocumentConverter()
    result = converter.convert(document_path)

    return result.document