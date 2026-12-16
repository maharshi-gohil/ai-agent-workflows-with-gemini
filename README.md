# AI Agent Workflows with Gemini

Python implementations of document search, tool calling, and agent workflows with the Gemini API. The [Document Knowledge System](projects/01_document_knowledge_system/) brings retrieval and generation together in a local application. The [examples](examples/) isolate individual patterns, from structured responses to human approval for file edits.

**[Explore the application](projects/01_document_knowledge_system/README.md) · [Inspect the coding agent](examples/04_agent_orchestration/01_coding_agent.py) · [Run a local demo](#run-a-local-demo)**

## Featured project · Document Knowledge System

Ask a question about the [Docling technical report](https://arxiv.org/abs/2408.09869) and inspect the passages behind the answer. The Streamlit interface shows the generated response alongside retrieved text, page numbers, and section headings. A command-line interface uses the same question-answering pipeline.

For example, ask *“How does Docling extract tables?”* and compare each numbered citation with the corresponding passage. This makes it possible to check whether the search found relevant evidence and whether the answer reflects it.

| Stage | Implementation | Engineering decision |
| --- | --- | --- |
| Prepare the PDF | [Docling chunking](projects/01_document_knowledge_system/src/document_knowledge_system/chunking.py) and [source metadata](projects/01_document_knowledge_system/src/document_knowledge_system/index_records.py) | Preserve the document structure and page references so readers can trace passages back to the PDF. |
| Build the index | [Gemini embeddings](projects/01_document_knowledge_system/src/document_knowledge_system/embeddings.py) and [LanceDB storage](projects/01_document_knowledge_system/src/document_knowledge_system/vector_store.py) | Build the index separately so each question can reuse the stored document vectors. |
| Answer a question | [Retrieval](projects/01_document_knowledge_system/src/document_knowledge_system/retrieval.py) and [generation](projects/01_document_knowledge_system/src/document_knowledge_system/generation.py) | Retrieve three passages by default and instruct Gemini to cite supporting passages and flag gaps in the evidence. |

**Scope.** The app handles one PDF and one question at a time. It runs locally and sends document chunks, questions, and retrieved context to the Gemini API. The [test suite](projects/01_document_knowledge_system/tests/) checks pipeline behavior, including [retrieval ranking](projects/01_document_knowledge_system/tests/test_retrieval.py) and [source ordering](projects/01_document_knowledge_system/tests/test_qa.py). Live answer accuracy and citation quality remain unmeasured.

[Setup and indexing guide](projects/01_document_knowledge_system/README.md#local-setup) · [Streamlit app](projects/01_document_knowledge_system/app.py) · [Q&A pipeline](projects/01_document_knowledge_system/src/document_knowledge_system/qa.py) · [Run the tests](projects/01_document_knowledge_system/README.md#run-the-tests)

## Agent and workflow examples

| Topic | What to inspect |
| --- | --- |
| [Foundations](examples/01_foundations/) | Structured output, function calling, conversation memory, and retrieval from a local knowledge base. |
| [Workflow patterns](examples/02_workflow_patterns/) | Prompt chaining, routing, and concurrent tasks with Python's `asyncio`. |
| [Reliability](examples/03_reliability/) | Error recovery and human approval within a workflow. |
| [Coding agent](examples/04_agent_orchestration/) | A ten-step agent loop with workspace path checks and approval before file edits. |
| [Knowledge systems](examples/05_knowledge_systems/) | Semantic search, persistent indexes, and [manual test cases for document Q&A](examples/05_knowledge_systems/05_document_rag_test_cases.md). |
| [Model Context Protocol (MCP)](examples/06_mcp/) | Tool discovery over stdio and HTTP, a [Gemini HTTP client](examples/06_mcp/08_gemini_http_client.py), and a [Dockerized server](examples/06_mcp/Dockerfile). |

## Run a local demo

Try MCP tool discovery and execution without a Gemini API key. With Git and [uv](https://docs.astral.sh/uv/) installed, run the following commands.

```sh
git clone https://github.com/maharshi-gohil/ai-agent-workflows-with-gemini.git
cd ai-agent-workflows-with-gemini
uv run examples/06_mcp/02_stdio_client.py
```

The [client](examples/06_mcp/02_stdio_client.py) starts a local [calculator server](examples/06_mcp/01_tool_server.py), discovers the `add` tool, prints its input schema, and calls it with `2` and `3`. The final lines should read

```text
Tool error: False
Result: {'result': 5}
```

For examples that call Gemini, create a private `.env` file in the repository root with `GEMINI_API_KEY=your_api_key`. Then run a script such as `uv run examples/01_foundations/03_tool_calling.py`. Gemini API usage may incur charges.

The Document Knowledge System has its own dependencies, lockfile, and `.env` file. Follow its [project guide](projects/01_document_knowledge_system/README.md) to prepare the PDF, build the index, and launch Streamlit.

## Learning path and credits

I built this repository while following Dave Ebbelaar’s [Python for AI & Agents course](https://www.youtube.com/playlist?list=PL-Y17yukoyy0SupAJSPQYg_Lvre9Kt9EG). I used his [AI Cookbook](https://github.com/daveebbelaar/ai-cookbook) as a code reference for the workflow examples and document processing.

The [coding agent](examples/04_agent_orchestration/) draws on Dave’s [Single-File AI Agent Tutorial](https://github.com/daveebbelaar/single-file-ai-agent-tutorial/tree/master). I adapted the tool loop for Gemini and added workspace boundaries, protected paths, and an approval step for edits.

Next, I plan to compare the current vector search with hybrid retrieval using BM25, embeddings, and reranking, then explore automation and full-stack AI applications.
