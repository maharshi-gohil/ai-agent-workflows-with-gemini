# Chunking

Chunking is the process of dividing a larger document into smaller units that can be processed and retrieved independently. Instead of representing an entire document with one embedding, a retrieval system usually creates embeddings for multiple chunks so that specific sections can be matched to a user's query.

A chunk should contain enough context to preserve meaningful information without becoming unnecessarily large. If chunks are too small, related ideas may be separated and important context can be lost. If chunks are too large, the embedding may represent several unrelated topics, which can make retrieval less precise.

Several chunking strategies are possible. Fixed-size chunking splits text according to a predefined number of characters or tokens. Paragraph-aware chunking uses natural paragraph boundaries, while structure-aware approaches may use headings, sections, or other document features. More advanced systems can also use semantic or model-assisted methods to decide where topic boundaries occur.

Chunk overlap is sometimes used to preserve context across neighboring chunks. When overlap is enabled, a portion of the previous chunk is repeated in the next chunk. This can reduce the chance that an important idea is separated exactly at a chunk boundary, although excessive overlap increases storage requirements and can create redundant retrieval results.

Chunking is part of the indexing process and directly affects retrieval quality. The best strategy depends on the structure of the source documents, the embedding model, expected query patterns, and the amount of context needed to answer questions. A more complex chunking method is not automatically better than a simple one.

Each generated chunk can also carry metadata such as its source document, chunk identifier, section name, or position within the original document. This metadata allows later stages of the knowledge system to trace retrieved text back to its source and makes the index easier to inspect, debug, and update.