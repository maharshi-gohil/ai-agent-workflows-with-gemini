"""
Semantic Retrieval

Represent text chunks as embeddings and retrieve the most relevant
chunks for a query using cosine similarity.
"""

import math

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client()

MODEL_NAME = "gemini-embedding-2"
EMBEDDING_DIM = 768
TOP_K = 2

chunks = [
    {
        "id": "chunk_001",
        "title": "Embeddings",
        "text": (
            "Embeddings represent text as numerical vectors so that "
            "semantically related text can be compared mathematically."
        ),
    },
    {
        "id": "chunk_002",
        "title": "Chunking",
        "text": (
            "Large documents are divided into smaller meaningful sections "
            "before they are indexed for retrieval."
        ),
    },
    {
        "id": "chunk_003",
        "title": "Tool Calling",
        "text": (
            "Tool calling allows a language model to request that external "
            "software perform an operation on its behalf."
        ),
    },
    {
        "id": "chunk_004",
        "title": "Recovery",
        "text": (
            "Retry and fallback strategies help applications recover from "
            "temporary failures in external services."
        ),
    },
    {
        "id": "chunk_005",
        "title": "Metadata",
        "text": (
            "Metadata records information such as a chunk's source, title, "
            "section, or page so retrieved evidence can be traced."
        ),
    },
]


for chunk in chunks:
    result = client.models.embed_content(
        model=MODEL_NAME,
        contents=chunk["text"],
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
        ),
    )

    chunk["embedding"] = result.embeddings[0].values


query = "How do we represent text so that similar meanings can be compared?"

query_result = client.models.embed_content(
    model=MODEL_NAME,
    contents=query,
    config=types.EmbedContentConfig(
        output_dimensionality=EMBEDDING_DIM,
    ),
)

query_embedding = query_result.embeddings[0].values

print("Query:", query)


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b, strict=True))

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")

    return dot_product / (magnitude_a * magnitude_b)


scored_chunks = []

for chunk in chunks:
    score = cosine_similarity(
        query_embedding,
        chunk["embedding"],
    )

    scored_chunks.append(
        {
            "id": chunk["id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": score,
        }
    )

scored_chunks.sort(
    key=lambda item: item["score"],
    reverse=True,
)

top_chunks = scored_chunks[:TOP_K]


print("\nTop retrieved chunks:")

for rank, chunk in enumerate(top_chunks, start=1):
    print(f"\nRank {rank}")
    print("Title:", chunk["title"])
    print("Score:", round(chunk["score"], 4))
    print("Text:", chunk["text"])