def build_index_records(chunks):
    records = []

    for chunk in chunks:
        page_numbers = sorted(
            {prov.page_no for item in chunk.meta.doc_items for prov in item.prov}
        )

        record = {
            "text": chunk.text,
            "metadata": {
                "filename": (
                    chunk.meta.origin.filename
                    if chunk.meta.origin is not None
                    else None
                ),
                "page_numbers": page_numbers or None,
                "title": (chunk.meta.headings[0] if chunk.meta.headings else None),
            },
        }

        records.append(record)

    return records