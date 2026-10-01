from document_knowledge_system import qa


def test_answer_question_returns_answer_and_ordered_sources(monkeypatch):
    client = object()
    table = object()
    question = "How does Docling extract tables?"

    sources = [
        {
            "text": "Layout analysis detects tables.",
            "metadata": {
                "filename": "report.pdf",
                "page_numbers": [2],
                "title": "Layout Analysis",
            },
            "_distance": 0.20,
        },
        {
            "text": "TableFormer recovers table structure.",
            "metadata": {
                "filename": "report.pdf",
                "page_numbers": [3, 4],
                "title": "Table Structure Recognition",
            },
            "_distance": 0.25,
        },
    ]

    expected_context = (
        "[1]\n"
        "Filename: report.pdf\n"
        "Pages: 2\n"
        "Heading: Layout Analysis\n"
        "Text:\n"
        "Layout analysis detects tables.\n\n"
        "[2]\n"
        "Filename: report.pdf\n"
        "Pages: 3, 4\n"
        "Heading: Table Structure Recognition\n"
        "Text:\n"
        "TableFormer recovers table structure."
    )
    expected_answer = "TableFormer recovers table structure [2]."

    def fake_retrieve_chunks(
        received_client,
        received_table,
        received_question,
        top_k=3,
    ):
        assert received_client is client
        assert received_table is table
        assert received_question == question
        assert top_k == 2
        return sources

    def fake_generate_answer(
        received_client,
        received_question,
        received_context,
    ):
        assert received_client is client
        assert received_question == question
        assert received_context == expected_context
        return expected_answer

    monkeypatch.setattr(qa, "retrieve_chunks", fake_retrieve_chunks)
    monkeypatch.setattr(qa, "generate_answer", fake_generate_answer)

    result = qa.answer_question(client, table, question, top_k=2)

    assert result == {
        "answer": expected_answer,
        "sources": sources,
    }