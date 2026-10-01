from lancedb.table import Table

from document_knowledge_system.embeddings import embed_text


def retrieve_chunks(
    client,
    table: Table,
    question: str,
    top_k: int = 3,
) -> list[dict]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    query_vector = embed_text(client, question)

    return (
        table.search(query_vector, vector_column_name="vector")
        .distance_type("cosine")
        .select(["text", "metadata", "_distance"])
        .limit(top_k)
        .to_list()
    )