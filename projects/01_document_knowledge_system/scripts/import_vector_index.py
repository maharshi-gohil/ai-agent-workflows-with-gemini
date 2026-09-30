from pathlib import Path

import lancedb
from document_knowledge_system.embedding_io import load_embedded_records
from document_knowledge_system.vector_store import create_vector_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = PROJECT_ROOT / "data/index/embedded_records.json"
DATABASE_PATH = PROJECT_ROOT / "data/lancedb"
TABLE_NAME = "document_chunks"


def main():
    records = load_embedded_records(INDEX_PATH)

    create_vector_table(
        records=records,
        database_path=DATABASE_PATH,
        table_name=TABLE_NAME,
    )

    print(f"Created table: {TABLE_NAME}")
    print(f"Database: {DATABASE_PATH}")

    database = lancedb.connect(str(DATABASE_PATH))
    table = database.open_table(TABLE_NAME)

    print(f"\nRecords loaded from JSON: {len(records)}")
    print(f"Records stored in LanceDB: {table.count_rows()}")

    sample_records = table.head(1).to_pylist()

    if sample_records:
        sample = sample_records[0]

        print(f"\nSample text: {sample['text'][:200]}")
        print(f"Metadata: {sample['metadata']}")
        print(f"Vector dimensions: {len(sample['vector'])}")
        print(f"First five values: {sample['vector'][:5]}")


if __name__ == "__main__":
    main()