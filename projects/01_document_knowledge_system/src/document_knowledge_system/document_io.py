from pathlib import Path

from docling_core.types.doc import DoclingDocument


def save_document(document: DoclingDocument, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save_as_json(output_path)


def load_document(document_path: Path) -> DoclingDocument:
    return DoclingDocument.load_from_json(document_path)