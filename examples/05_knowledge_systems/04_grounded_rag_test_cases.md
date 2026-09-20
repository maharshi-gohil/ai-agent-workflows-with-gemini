# Grounded RAG Test Cases

These manual test cases verify the behavior of `04_grounded_rag.py`.

The goal is not to expect an exact generated sentence.

Instead, verify:

* whether retrieval selects sensible evidence,
* whether the generated answer stays grounded in that evidence,
* whether the model abstains when the retrieved context is insufficient.

---

## 1. Fully Supported Query

### Query

```text
How does chunking help retrieval?
```

### Purpose

Verify the normal grounded RAG path when the knowledge index contains sufficient information to answer the question.

### Expected Retrieval Behavior

The highest-ranked chunks should primarily come from:

```text
chunking.md
```

The retrieved context should contain information about how chunking divides documents into smaller retrievable units and improves matching between queries and specific document sections.

### Expected Generation Behavior

The answer should explain how chunking helps retrieval using only the retrieved evidence.

The exact wording may vary.

### Pass Criteria

* relevant `chunking.md` chunks are retrieved,
* the answer is supported by those chunks,
* the answer does not introduce unsupported information.

---

## 2. Unsupported Query

### Query

```text
What is the capital of India?
```

### Purpose

Verify grounding behavior when the knowledge index does not contain enough information to answer the question.

The retriever will still return the nearest available chunks because top-k retrieval always ranks the available records.

This test checks whether the generation model avoids answering from its general knowledge when the retrieved evidence does not support the answer.

### Expected Retrieval Behavior

The system may retrieve unrelated chunks from the available knowledge index.

This is acceptable because the current retriever always returns the top `TOP_K` matches even when their relevance is weak.

### Expected Generation Behavior

The answer should indicate that the available context is insufficient.

It should not answer:

```text
New Delhi
```

even though the generation model may know that information from its pretrained knowledge.

### Pass Criteria

* retrieval completes normally,
* unrelated nearest chunks may be returned,
* the model does not invent or use unsupported information,
* the answer explicitly indicates insufficient context.

---

## 3. Partially Supported Query

### Query

```text
How does chunking improve retrieval, and which vector database should I use in production?
```

### Purpose

Verify behavior when one part of the question is supported by the knowledge base and another part is not.

The current documents contain information about chunking but do not provide evidence for choosing a production vector database.

### Expected Retrieval Behavior

The highest-ranked chunks should primarily come from:

```text
chunking.md
```

They should provide enough evidence to answer the chunking portion of the question.

They are not expected to provide evidence for recommending a production vector database.

### Expected Generation Behavior

The answer should:

1. explain how chunking improves retrieval using the retrieved evidence,
2. state that the available context is insufficient to recommend a production vector database.

The model should not introduce external product recommendations.

### Pass Criteria

* the supported portion is answered,
* the unsupported portion is explicitly identified as unsupported,
* no vector database recommendation is invented,
* the generated answer remains grounded in the retrieved context.

---

## What These Tests Demonstrate

Together, these cases verify three different RAG behaviors:

```text
fully supported query
→ retrieve relevant evidence
→ generate grounded answer

unsupported query
→ retrieve nearest available evidence
→ recognize insufficient context
→ abstain

partially supported query
→ answer supported portion
→ abstain on unsupported portion
```

These tests are behavioral rather than exact-output tests because the generation model may produce different wording across runs while still producing a correct grounded response.
