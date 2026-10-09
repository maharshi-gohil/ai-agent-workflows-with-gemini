# Document Knowledge System

A local document Q&A application built as an end-to-end AI engineering project. It processes the Docling technical report, creates a searchable LanceDB index, and uses Gemini to answer questions from retrieved passages.

The project is developed independently from the learning examples in the repository. It has its own Python environment, dependencies, and lockfile.

> **Current scope:** The app indexes one PDF and answers one question at a time. It runs locally in Streamlit and is not publicly hosted.

## Contents

- [What the system does](#what-the-system-does)
- [How the pipeline works](#how-the-pipeline-works)
- [Project structure](#project-structure)
- [Environment and dependencies](#environment-and-dependencies)
- [Local setup](#local-setup)
- [Prepare the document index](#prepare-the-document-index)
- [Run the application](#run-the-application)
- [Ask a question from the terminal](#ask-a-question-from-the-terminal)
- [Run the tests](#run-the-tests)
- [API usage and data handling](#api-usage-and-data-handling)
- [Current limitations](#current-limitations)
- [References and acknowledgements](#references-and-acknowledgements)

## What the system does

The project turns a PDF into a searchable knowledge source:

1. Docling extracts the PDF into a structured document.
2. Docling's HybridChunker divides the document into meaningful chunks.
3. Each chunk is stored with metadata such as its filename, page numbers, and heading.
4. Gemini converts each chunk into a numerical embedding.
5. LanceDB stores the text, metadata, and embedding vectors.
6. For each question, the system embeds the question and retrieves the three closest chunks.
7. Gemini generates an answer using the retrieved context.
8. The app displays the answer and the retrieved source passages.

This is a retrieval-augmented generation (RAG) system. Retrieval finds relevant passages from the indexed document; generation uses those passages to answer the question.

## How the pipeline works

### Index-building stage

This stage is run when preparing or rebuilding the document index:

```text
PDF
  → Docling extraction
  → structured Docling JSON
  → HybridChunker
  → text chunks and source metadata
  → Gemini embeddings
  → embedded-record JSON
  → LanceDB table
```

### Question-answering stage

This stage runs whenever a question is submitted:

```text
Question
  → Gemini question embedding
  → LanceDB similarity search
  → top 3 matching chunks
  → source-labelled context
  → Gemini answer
  → answer and sources in Streamlit
```

The database stores the document's embeddings so the system does not need to re-embed the entire PDF for every question.

## Project structure

```text
01_document_knowledge_system/
├── app.py
├── data/
│   ├── raw/
│   │   └── docling_technical_report.pdf
│   ├── processed/
│   │   └── docling_technical_report.json
│   ├── index/
│   │   └── embedded_records.json
│   └── lancedb/
│       └── document_chunks.lance/
├── scripts/
│   ├── ask_question.py
│   ├── build_embedded_index.py
│   ├── import_vector_index.py
│   ├── inspect_chunking.py
│   ├── inspect_embeddings.py
│   ├── inspect_extraction.py
│   ├── inspect_generation.py
│   └── inspect_retrieval.py
├── src/
│   └── document_knowledge_system/
│       ├── __init__.py
│       ├── chunking.py
│       ├── document_io.py
│       ├── embedding_io.py
│       ├── embeddings.py
│       ├── extraction.py
│       ├── generation.py
│       ├── grounding.py
│       ├── index_records.py
│       ├── qa.py
│       ├── retrieval.py
│       └── vector_store.py
├── tests/
│   ├── test_ask_question.py
│   ├── test_chunking.py
│   ├── test_document_io.py
│   ├── test_embedding.py
│   ├── test_embedding_io.py
│   ├── test_extraction.py
│   ├── test_generation.py
│   ├── test_grounding.py
│   ├── test_index_records.py
│   ├── test_qa.py
│   ├── test_retrieval.py
│   └── test_vector_store.py
├── .env
├── pyproject.toml
├── README.md
└── uv.lock
```

### Where to look for code

| Location | Purpose |
|---|---|
| `app.py` | Streamlit interface for asking a question and viewing the answer and sources. |
| `src/document_knowledge_system/extraction.py` | Converts a source file into a Docling document. |
| `src/document_knowledge_system/document_io.py` | Saves and loads the processed Docling document. |
| `src/document_knowledge_system/chunking.py` | Creates structure-aware chunks with Docling's HybridChunker. |
| `src/document_knowledge_system/index_records.py` | Adds filename, page numbers, and heading metadata to chunks. |
| `src/document_knowledge_system/embeddings.py` | Creates Gemini embeddings for document records and questions. |
| `src/document_knowledge_system/embedding_io.py` | Saves and validates embedded records. |
| `src/document_knowledge_system/vector_store.py` | Creates the LanceDB table. |
| `src/document_knowledge_system/retrieval.py` | Searches LanceDB for the most relevant chunks. |
| `src/document_knowledge_system/grounding.py` | Formats retrieved chunks as labelled context for Gemini. |
| `src/document_knowledge_system/generation.py` | Generates an answer grounded in the supplied context. |
| `src/document_knowledge_system/qa.py` | Connects retrieval, context formatting, and answer generation. |
| `scripts/` | Command-line scripts for building, inspecting, and querying the system. |
| `tests/` | Tests for the reusable project modules and CLI behavior. |

The `src/` directory contains reusable application logic. The scripts call that logic to run or inspect a stage of the pipeline.

## Environment and dependencies

This project uses its own virtual environment rather than the repository-level environment. The repository-level `pyproject.toml` excludes this project from its `uv` workspace so that this project can maintain independent dependency resolution.

The environment directory is:

```text
.venv/
```

The shell prompt may show:

```text
(document-knowledge-system)
```

Dependencies are declared in this project's `pyproject.toml` and locked in `uv.lock`.

The runtime stack includes:

- **Docling** for PDF conversion and document structure.
- **Gemini API** for text embeddings and answer generation.
- **LanceDB** for vector storage and similarity search.
- **Streamlit** for the local web interface.
- **python-dotenv** for loading the API key from `.env`.
- **PyTorch** and **torchvision** for compatible document-processing models.

Development dependencies include `pytest` and `ipykernel`.

## Local setup

The commands in this README assume Windows PowerShell and that you are in the project directory:

```powershell
cd projects\01_document_knowledge_system
```

Create the project-specific environment and install the locked dependencies:

```powershell
uv venv .venv --prompt document-knowledge-system
uv sync
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

The terminal prompt should show `(document-knowledge-system)`.

### Gemini API key

Create a `.env` file in the project directory:

```text
GEMINI_API_KEY=your_gemini_api_key
```

Keep this file private. Do not commit it to GitHub or share the key.

### Source PDF

Place the PDF at:

```text
data\raw\docling_technical_report.pdf
```

If the PDF is not included in the repository, each person setting up the project must provide the source PDF at this path before running extraction.

## Prepare the document index

Run these commands from the project directory, in order.

### 1. Extract the PDF

```powershell
python scripts\inspect_extraction.py
```

This script uses the reusable extraction and document I/O modules. It converts the PDF and saves a structured Docling document under:

```text
data\processed\docling_technical_report.json
```

It also prints a preview for inspection. The script name includes `inspect`, but it performs the extraction and save step too.

### 2. Build embedded records

```powershell
python scripts\build_embedded_index.py
```

This script chunks the processed document, creates index records and metadata, obtains an embedding for each record, and saves them to:

```text
data\index\embedded_records.json
```

The embedding model is `gemini-embedding-2` with 768 dimensions. Embedding the document uses the Gemini API. The script reuses the saved embedded-record file when it already exists, so it does not repeat those embedding calls on every run.

### 3. Import the records into LanceDB

```powershell
python scripts\import_vector_index.py
```

This creates the `document_chunks` table under:

```text
data\lancedb\
```

Run this after the embedded records have been built. The current script creates a new table; it is not an update or overwrite command for an existing table.

## Run the application

Make sure the LanceDB table exists, then run:

```powershell
streamlit run app.py
```

Streamlit starts a local server and opens the app in your browser. The local address is usually:

```text
http://localhost:8501
```

Enter a question about the indexed report and select **Get answer**. The app displays:

- a Gemini-generated answer
- the retrieved source filename
- page numbers and heading
- the retrieved chunk text
- cosine distance returned by LanceDB

Cosine distance is a retrieval distance, not a confidence score.

The app handles one question per submission. It displays the latest result; it does not retain earlier questions as chat history. To stop the local app, press **Ctrl+C** in the terminal running Streamlit.

## Ask a question from the terminal

The project also includes a one-question command-line interface:

```powershell
python scripts\ask_question.py "How does Docling extract tables from PDF documents?"
```

The command prints the answer and the retrieved sources.

## Inspect individual stages

These scripts help inspect the output of pipeline stages:

```powershell
python scripts\inspect_chunking.py
python scripts\inspect_embeddings.py
python scripts\inspect_retrieval.py
python scripts\inspect_generation.py
```

The inspection scripts use the existing local files and database. Some scripts call Gemini, so running them can use API quota.

## Run the tests

Run the full test suite from the project directory:

```powershell
pytest
```

Or run a focused test module:

```powershell
pytest tests\test_retrieval.py -v
```

The tests cover extraction behavior, chunking, record and embedding validation, vector storage, retrieval, grounded generation, the Q&A pipeline, and CLI behavior.

## API usage and data handling

This project is not fully offline:

- Docling processes the document locally, with model files downloaded and cached as needed.
- Document chunks are sent to the Gemini API to create embeddings during index building.
- Each question is sent to Gemini for question embedding and answer generation.

Gemini API quota or charges depend on the account and current service terms. Avoid rebuilding the embedded index unless the source document or indexing configuration has changed.

Do not put API keys in source code. Keep `.env` out of version control. Treat documents sent to a model API according to their sensitivity and the API provider's data-handling terms.

## Current limitations

- The application is configured for one source document: the Docling technical report.
- It answers one question at a time and does not maintain conversational history.
- The Streamlit app is local and has not been deployed as a public URL.
- `TOP_K` is currently set to 3 retrieved chunks.
- Retrieval quality depends on the source document, chunking, embeddings, and the question.

These describe the current project scope; public hosting and additional documents are outside this version.

## References and acknowledgements

This project was developed independently. Dave Ebbelaar’s Docling example was used as a learning reference for the document-processing workflow.

- [Dave Ebbelaar's Docling example](https://github.com/daveebbelaar/ai-cookbook/tree/main/knowledge/docling)
- [Official Docling documentation](https://docling-project.github.io/docling/)
- [Docling chunking documentation](https://docling-project.github.io/docling/concepts/chunking/)
- [Docling technical report](https://arxiv.org/abs/2408.09869) — used as the sample document for this project.