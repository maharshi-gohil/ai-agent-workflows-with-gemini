from pathlib import Path

import lancedb
from lancedb.pydantic import LanceModel, Vector
from lancedb.table import Table

from document_knowledge_system.embeddings import EMBEDDING_DIM


class ChunkMetadata(LanceModel):
    filename: str | None
    page_numbers: list[int] | None
    title: str | None


class ChunkRecord(LanceModel):
    text: str
    metadata: ChunkMetadata
    vector: Vector(EMBEDDING_DIM)


def create_vector_table(
    records: list[dict],
    database_path: Path,
    table_name: str,
) -> Table:
    if not records:
        raise ValueError("Cannot create a vector table from empty records.")

    rows = [
        {
            "text": record["text"],
            "metadata": record["metadata"],
            "vector": record["embedding"],
        }
        for record in records
    ]

    database_path.mkdir(parents=True, exist_ok=True)
    database = lancedb.connect(str(database_path))

    return database.create_table(
        table_name,
        data=rows,
        schema=ChunkRecord,
        mode="create",
    )