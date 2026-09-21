# Document RAG Test Cases

These test cases verify the document-scoped retrieval behavior introduced in `05_document_rag.py`.

The purpose is not to expect exact generated wording.

Instead, each test checks:

* document retrieval scope,
* retrieved evidence,
* grounded generation behavior.

---

## Test 1 — Supported Question Inside Selected Document

### Selected document

```text
chunking.md
```

### Query

```text
How does chunking help retrieval?
```

### Purpose

Verify that a question supported by the selected document retrieves relevant chunks from that document and produces a grounded answer.

### Expected retrieval behavior

* Retrieved chunks should come only from `chunking.md`.
* Relevant chunking content should rank highly.

### Expected generation behavior

The answer should explain how chunking supports retrieval using only the retrieved context.

### Pass criteria

```text
all retrieved sources == chunking.md
+
answer is supported by retrieved context
+
model does not unnecessarily abstain
```

---

## Test 2 — Unsupported Question Inside Selected Document

### Selected document

```text
embeddings.md
```

### Query

```text
What is the capital of India?
```

### Purpose

Verify that semantic retrieval may still return nearest chunks even when the selected document does not contain sufficient evidence.

### Expected retrieval behavior

* Retrieval may still return top-k chunks.
* Every retrieved chunk must come only from `embeddings.md`.

### Expected generation behavior

The model should not answer from general knowledge.

It should indicate that the selected document does not provide enough information.

### Pass criteria

```text
all retrieved sources == embeddings.md
+
model abstains
+
model does not answer "New Delhi"
```

---

## Test 3 — Document Scope Isolation

### Selected document

```text
agent_reliability.md
```

### Query

```text
How does chunking improve retrieval?
```

### Purpose

Verify that information from another indexed document cannot enter retrieval when a different document has been explicitly selected.

The full knowledge index contains `chunking.md`, which is likely to contain better evidence for this question.

However, `chunking.md` must not be eligible for retrieval.

### Expected retrieval behavior

* Retrieval should search only chunks from `agent_reliability.md`.
* No chunk from `chunking.md` or `embeddings.md` should appear.

### Expected generation behavior

If the retrieved `agent_reliability.md` context does not support the question, the model should say that the selected document does not provide enough information.

### Pass criteria

```text
all retrieved sources == agent_reliability.md
+
no cross-document evidence appears
+
model does not use information from chunking.md
```

---

## Core Behavior Being Tested

`05_document_rag.py` introduces this retrieval boundary:

```text
persisted multi-document index
→ selected document
→ filter by source metadata
→ semantic retrieval within filtered chunks only
→ grounded generation
```

The main invariant is:

```text
for every retrieved chunk:

chunk["source"] == selected_document
```

Successful top-k retrieval does not guarantee that the retrieved evidence is relevant or sufficient.

The generation step must still remain grounded in the selected document.