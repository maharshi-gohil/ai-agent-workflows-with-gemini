from document_knowledge_system.grounding import format_context


def test_format_context_preserves_sources_and_order():
    chunks = [
        {
            "text": "TableFormer predicts table structure.",
            "metadata": {
                "filename": "report.pdf",
                "page_numbers": [3, 4],
                "title": "Table Structure Recognition",
            },
            "_distance": 0.2020,
        },
        {
            "text": "Docling optionally applies OCR.",
            "metadata": {
                "filename": "report.pdf",
                "page_numbers": [2],
                "title": "Introduction",
            },
            "_distance": 0.2116,
        },
    ]

    context = format_context(chunks)

    expected = (
        "[1]\n"
        "Filename: report.pdf\n"
        "Pages: 3, 4\n"
        "Heading: Table Structure Recognition\n"
        "Text:\n"
        "TableFormer predicts table structure.\n\n"
        "[2]\n"
        "Filename: report.pdf\n"
        "Pages: 2\n"
        "Heading: Introduction\n"
        "Text:\n"
        "Docling optionally applies OCR."
    )

    assert context == expected


def test_format_context_handles_missing_metadata():
    chunks = [
        {
            "text": "A passage without source details.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
        }
    ]

    context = format_context(chunks)

    assert context == (
        "[1]\n"
        "Filename: Not provided\n"
        "Pages: Not provided\n"
        "Heading: Not provided\n"
        "Text:\n"
        "A passage without source details."
    )


def test_format_context_handles_no_chunks():
    assert format_context([]) == ""