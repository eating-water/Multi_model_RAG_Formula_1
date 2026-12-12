# MM_RAG — Multimodal RAG Pipeline for F1 FIA Regulations

## What this is

A multimodal Retrieval-Augmented Generation system for answering technical questions on F1 FIA regulations. FIA rulebooks mix dense text, tables, and diagrams — plain text-only RAG misses table structure and can't read diagrams, causing hallucinated or ungrounded answers. This pipeline retrieves across text, tables, and images together, and grounds every answer in the source regulation text/telemetry data.

## Features

- Ingests FIA regulation PDFs — extracts text, tables, and diagrams separately (not flattened into one blob)
- Diagram/image understanding via vision model, so schematics and technical drawings are searchable
- Combines regulation text with real F1 telemetry data (via FastF1) for grounded, data-backed answers
- Semantic search over embedded chunks, returns most relevant regulation passages + supporting data
- Chat-style Streamlit UI for querying

## Tech Stack

**Core RAG**
- ChromaDB — vector store
- Sentence Transformers (`all-MiniLM-L6-v2`) — embeddings
- Groq API / LLaMA-3.3-70b — LLM inference

**Data Ingestion**
- pdfplumber — PDF text + table extraction
- Groq Vision / llama-4-scout — diagram/image understanding
- FastF1 — F1 telemetry data
- Pandas — CSV/telemetry processing

**Frontend**
- Streamlit — UI

**Language**
- Python

## Architecture

```
FIA Regulation PDFs ──► pdfplumber ──► text + tables
                    └──► Groq Vision ──► diagram descriptions
F1 Telemetry (FastF1) ──► Pandas ──► structured data

        all → chunked → embedded (Sentence Transformers) → ChromaDB

User query (Streamlit) ──► embed query ──► ChromaDB retrieval
                        ──► Groq LLaMA-3.3-70b (context: retrieved chunks)
                        ──► grounded answer
```

## Setup

```bash
git clone <repo-url>
cd MM_RAG
pip install -r requirements.txt
```

Set your Groq API key:

```bash
export GROQ_API_KEY=your_key_here
```

## Usage

```bash
streamlit run app.py
```

Open the local Streamlit URL, upload/select FIA regulation PDFs, and query in natural language — e.g. *"What's the minimum floor edge height under current regs?"*

## Deployment

Cloud deployable — ingestion, embedding, and Streamlit app can be containerized and run on any cloud compute (Azure/AWS/GCP), with ChromaDB either local-persistent or swapped for a managed vector DB for scale.

## Status

Complete — pipeline functional end-to-end, from PDF/telemetry ingestion through grounded Q&A in Streamlit.
