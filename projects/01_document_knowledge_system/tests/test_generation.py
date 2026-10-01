from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from document_knowledge_system.generation import (
    MODEL_NAME,
    SYSTEM_INSTRUCTION,
    generate_answer,
)


def test_generate_answer_returns_text():
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(
        text="  Docling uses TableFormer [1].\n"
    )

    question = "How does Docling extract tables?"
    context = "[1]\nText:\nDocling uses TableFormer."

    answer = generate_answer(client, question, context)

    assert answer == "Docling uses TableFormer [1]."

    client.models.generate_content.assert_called_once()
    request = client.models.generate_content.call_args.kwargs

    assert request["model"] == MODEL_NAME
    assert question in request["contents"]
    assert context in request["contents"]
    assert request["config"].system_instruction == SYSTEM_INSTRUCTION
    assert request["config"].automatic_function_calling.disable is True


@pytest.mark.parametrize("question", ["", "   "])
def test_generate_answer_rejects_blank_question(question):
    client = Mock()

    with pytest.raises(ValueError, match="Question must not be empty"):
        generate_answer(
            client,
            question,
            context="[1]\nText:\nDocling uses TableFormer.",
        )

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize("context", ["", "   "])
def test_generate_answer_handles_empty_context(context):
    client = Mock()

    answer = generate_answer(
        client,
        question="How does Docling extract tables?",
        context=context,
    )

    assert answer == "I cannot answer because no document context was provided."
    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize("response_text", [None, "", "   "])
def test_generate_answer_rejects_missing_answer(response_text):
    client = Mock()
    client.models.generate_content.return_value = SimpleNamespace(text=response_text)

    with pytest.raises(RuntimeError, match="Gemini returned no answer text"):
        generate_answer(
            client,
            question="How does Docling extract tables?",
            context="[1]\nText:\nDocling uses TableFormer.",
        )