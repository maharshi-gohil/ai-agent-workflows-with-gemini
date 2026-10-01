import pytest
from document_knowledge_system import retrieval
from document_knowledge_system.embeddings import EMBEDDING_DIM
from document_knowledge_system.vector_store import create_vector_table


def test_retrieve_chunks_returns_ranked_results(tmp_path, monkeypatch):
    def vector(first, second):
        return [first, second] + [0.0] * (EMBEDDING_DIM - 2)

    metadata = {
        "filename": "report.pdf",
        "page_numbers": [3, 4],
        "title": "Table Structure Recognition",
    }

    records = [
        {
            "text": "Opposite direction.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
            "embedding": vector(-1.0, 0.0),
        },
        {
            "text": "Partially aligned.",
            "metadata": {
                "filename": None,
                "page_numbers": None,
                "title": None,
            },
            "embedding": vector(1.0, 1.0),
        },
        {
            "text": "Same direction.",
            "metadata": metadata,
            "embedding": vector(10.0, 0.0),
        },
    ]

    table = create_vector_table(
        records,
        tmp_path / "lancedb",
        "document_chunks",
    )

    client = object()
    question = "How are tables extracted?"
    calls = []

    def fake_embed_text(received_client, received_text):
        calls.append((received_client, received_text))
        return vector(1.0, 0.0)

    monkeypatch.setattr(retrieval, "embed_text", fake_embed_text)

    results = retrieval.retrieve_chunks(
        client,
        table,
        question,
        top_k=2,
    )

    assert calls == [(client, question)]
    assert len(results) == 2
    assert [result["text"] for result in results] == [
        "Same direction.",
        "Partially aligned.",
    ]
    assert results[0]["metadata"] == metadata
    assert results[1]["metadata"] == records[1]["metadata"]
    assert [result["_distance"] for result in results] == pytest.approx(
        [0.0, 1.0 - 2**-0.5],
        abs=1e-6,
    )
    assert all(set(result) == {"text", "metadata", "_distance"} for result in results)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3", None])
def test_retrieve_chunks_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k must be a positive integer"):
        retrieval.retrieve_chunks(
            client=None,
            table=None,
            question="How are tables extracted?",
            top_k=top_k,
        )


def test_retrieve_chunks_rejects_blank_question():
    with pytest.raises(ValueError, match="Embedding input must not be empty"):
        retrieval.retrieve_chunks(
            client=None,
            table=None,
            question="   ",
        )