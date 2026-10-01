def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks as source-labelled context."""
    source_blocks = []

    for source_number, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata") or {}

        filename = metadata.get("filename") or "Not provided"
        heading = metadata.get("title") or "Not provided"
        page_numbers = metadata.get("page_numbers")

        pages = (
            ", ".join(str(page) for page in page_numbers)
            if page_numbers
            else "Not provided"
        )

        source_block = (
            f"[{source_number}]\n"
            f"Filename: {filename}\n"
            f"Pages: {pages}\n"
            f"Heading: {heading}\n"
            f"Text:\n{chunk['text']}"
        )

        source_blocks.append(source_block)

    return "\n\n".join(source_blocks)