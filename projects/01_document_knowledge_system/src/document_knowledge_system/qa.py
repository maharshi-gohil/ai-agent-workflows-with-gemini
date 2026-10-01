from lancedb.table import Table

from document_knowledge_system.generation import generate_answer
from document_knowledge_system.grounding import format_context
from document_knowledge_system.retrieval import retrieve_chunks


def answer_question(
    client,
    table: Table,
    question: str,
    top_k: int = 3,
) -> dict:
    """Return a grounded answer and its retrieved source records."""
    sources = retrieve_chunks(client, table, question, top_k=top_k)
    context = format_context(sources)
    answer = generate_answer(client, question, context)

    return {
        "answer": answer,
        "sources": sources,
    }