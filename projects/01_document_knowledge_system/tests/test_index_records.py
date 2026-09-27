from types import SimpleNamespace

from document_knowledge_system.index_records import build_index_records


def test_build_index_records_preserves_metadata():
    chunk = SimpleNamespace(
        text="Embeddings represent text as vectors.",
        meta=SimpleNamespace(
            origin=SimpleNamespace(filename="example.pdf"),
            headings=["Embeddings"],
            doc_items=[
                SimpleNamespace(
                    prov=[
                        SimpleNamespace(page_no=3),
                        SimpleNamespace(page_no=1),
                    ]
                ),
                SimpleNamespace(
                    prov=[
                        SimpleNamespace(page_no=3),
                    ]
                ),
            ],
        ),
    )

    records = build_index_records([chunk])

    assert records == [
        {
            "text": "Embeddings represent text as vectors.",
            "metadata": {
                "filename": "example.pdf",
                "page_numbers": [1, 3],
                "title": "Embeddings",
            },
        }
    ]


def test_build_index_records_handles_missing_metadata():
    chunk = SimpleNamespace(
        text="Text without source details.",
        meta=SimpleNamespace(
            origin=None,
            headings=[],
            doc_items=[
                SimpleNamespace(prov=[]),
            ],
        ),
    )

    records = build_index_records([chunk])

    assert records == [
        {
            "text": "Text without source details.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
        }
    ]