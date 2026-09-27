from pathlib import Path

from document_knowledge_system.document_io import save_document
from document_knowledge_system.extraction import extract_document

document_path = Path("data/raw/docling_technical_report.pdf")
output_path = Path("data/processed/docling_technical_report.json")

document = extract_document(document_path)
save_document(document, output_path)

print(f"\nSaved structured document to: {output_path}")

print(type(document))
print(document.name)

markdown_output = document.export_to_markdown()

print("\n--- Markdown preview ---")
print(markdown_output[:2000])