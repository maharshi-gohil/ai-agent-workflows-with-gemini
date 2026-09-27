from pathlib import Path
from pprint import pprint

from document_knowledge_system.chunking import chunk_document
from document_knowledge_system.document_io import load_document

document_path = Path("data/processed/docling_technical_report.json")

document = load_document(document_path)
chunks = chunk_document(document)

print(f"Number of chunks: {len(chunks)}")

first_chunk = chunks[0]

print("\n--- Chunk type ---")
print(type(first_chunk))

print("\n--- Chunk text ---")
print(first_chunk.text)

metadata = first_chunk.meta.model_dump(mode="json")

print("\n--- Chunk metadata ---")
pprint(metadata)