from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from document_knowledge_system.embeddings import (
    EMBEDDING_DIM,
    MODEL_NAME,
    embed_text,
)


def test_embed_text_returns_vector():
    expected_vector = [0.1] * EMBEDDING_DIM
    response = SimpleNamespace(embeddings=[SimpleNamespace(values=expected_vector)])
    embed_content = Mock(return_value=response)
    client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))
    text = "title: Embeddings | text: Text represented as vectors."

    vector = embed_text(client, text)

    assert vector == expected_vector
    embed_content.assert_called_once()

    arguments = embed_content.call_args.kwargs
    assert arguments["model"] == MODEL_NAME
    assert arguments["contents"] == text
    assert arguments["config"].output_dimensionality == EMBEDDING_DIM


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_embed_text_rejects_blank_input(text):
    embed_content = Mock()
    client = SimpleNamespace(models=SimpleNamespace(embed_content=embed_content))

    with pytest.raises(ValueError, match="must not be empty"):
        embed_text(client, text)

    embed_content.assert_not_called()


@pytest.mark.parametrize(
    "embeddings",
    [
        None,
        [],
        [
            SimpleNamespace(values=[0.1] * EMBEDDING_DIM),
            SimpleNamespace(values=[0.2] * EMBEDDING_DIM),
        ],
    ],
    ids=["missing", "empty", "multiple"],
)
def test_embed_text_rejects_invalid_embedding_count(embeddings):
    response = SimpleNamespace(embeddings=embeddings)
    client = SimpleNamespace(
        models=SimpleNamespace(embed_content=Mock(return_value=response))
    )

    with pytest.raises(ValueError, match="Expected exactly one embedding"):
        embed_text(client, "Example text.")


@pytest.mark.parametrize(
    "values",
    [None, [], [0.1] * (EMBEDDING_DIM - 1)],
    ids=["missing", "empty", "wrong_dimension"],
)
def test_embed_text_rejects_invalid_vector(values):
    response = SimpleNamespace(embeddings=[SimpleNamespace(values=values)])
    client = SimpleNamespace(
        models=SimpleNamespace(embed_content=Mock(return_value=response))
    )

    with pytest.raises(
        ValueError,
        match=f"Expected a {EMBEDDING_DIM}-dimensional vector",
    ):
        embed_text(client, "Example text.")