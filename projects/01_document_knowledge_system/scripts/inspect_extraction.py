from pathlib import Path

from document_knowledge_system.extraction import extract_document

document_path = Path("data/raw/docling_technical_report.pdf")

document = extract_document(document_path)

print(type(document))
print(document.name)

markdown_output = document.export_to_markdown()

print("\n--- Markdown preview ---")
print(markdown_output[:2000])