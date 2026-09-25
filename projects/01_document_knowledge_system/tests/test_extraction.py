from pathlib import Path

import pytest

from document_knowledge_system.extraction import extract_document


def test_extract_document_raises_for_missing_file():
    missing_path = Path("data/raw/does_not_exist.pdf")

    with pytest.raises(FileNotFoundError):
        extract_document(missing_path)