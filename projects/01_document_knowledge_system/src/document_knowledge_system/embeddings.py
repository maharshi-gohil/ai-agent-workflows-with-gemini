from google.genai import types

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 768


def build_embedding_input(record: dict) -> str:
    text = record["text"]
    title = record["metadata"].get("title")

    if title is not None and title.strip():
        return f"title: {title.strip()} | text: {text}"

    return text


def embed_text(client, text: str) -> list[float]:
    if not text.strip():
        raise ValueError("Embedding input must not be empty.")

    config = types.EmbedContentConfig(
        output_dimensionality=EMBEDDING_DIM,
    )

    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=text,
        config=config,
    )

    if not response.embeddings or len(response.embeddings) != 1:
        raise ValueError("Expected exactly one embedding.")

    vector = response.embeddings[0].values

    if vector is None or len(vector) != EMBEDDING_DIM:
        raise ValueError(f"Expected a {EMBEDDING_DIM}-dimensional vector.")

    return vector


def embed_records(client, records: list[dict]) -> list[dict]:
    embedded_records = []

    for record in records:
        embedding_input = build_embedding_input(record)
        vector = embed_text(client, embedding_input)

        embedded_records.append(
            {
                "text": record["text"],
                "metadata": record["metadata"],
                "embedding": vector,
            }
        )

    return embedded_records