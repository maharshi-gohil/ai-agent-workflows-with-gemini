from google.genai import types

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 768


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