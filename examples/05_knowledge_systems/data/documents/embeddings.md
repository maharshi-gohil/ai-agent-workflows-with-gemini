# Embeddings

Embeddings are numerical vector representations of data such as text, images, or audio. An embedding model converts an input into a fixed-dimensional vector where the position of that vector captures information about the input's meaning or characteristics. Inputs with similar meaning tend to produce vectors that are closer together in the embedding space.

For text, embeddings allow variable-length language to be represented using vectors of the same dimensionality. A single sentence, paragraph, or document can therefore be converted into a numerical representation that can be compared mathematically with other text embeddings. The embedding vector itself is not intended to be interpreted one dimension at a time; its value comes from the relationships between vectors.

Similarity between embeddings can be measured using techniques such as cosine similarity. Cosine similarity compares the direction of two vectors rather than their absolute magnitude. When a query embedding is compared against a collection of document or chunk embeddings, the similarity scores can be used to rank which pieces of text are most semantically related to the query.

Embeddings are commonly used in semantic search, recommendation systems, clustering, classification, duplicate detection, and retrieval-augmented generation systems. In a retrieval system, source documents can be split into chunks and embedded during an indexing phase. At query time, only the new query needs to be embedded before it is compared with the stored chunk embeddings.

An embedding does not contain a perfect or lossless copy of the original text. It is a learned numerical representation optimized to preserve useful semantic relationships. Retrieval quality therefore depends not only on the embedding model but also on factors such as document quality, chunk boundaries, metadata, the search strategy, and the way the user's query is expressed.