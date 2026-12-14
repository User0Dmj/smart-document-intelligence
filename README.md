# Smart Document Intelligence

A lightweight, local-first PDF assistant for searching documents and surfacing source-grounded passages.

The first version deliberately uses **extractive retrieval**, not an LLM. It retrieves passages from the uploaded PDF and shows their page numbers so that users can verify the source instead of receiving an unsupported generated answer.

## Features

- Upload a PDF in a local Streamlit interface.
- Extract text page by page.
- Split text into overlapping chunks while retaining page references.
- Search using TF-IDF and cosine similarity.
- Display the most relevant passages with page numbers and relevance scores.
- Work locally without a paid API key or a cloud service.
- Gracefully report when no useful passage is found.

## Technology

Python · Streamlit · pypdf · scikit-learn · TF-IDF · cosine similarity · pytest

## Requirements

- Python 3.10 or later
- pip

## Run locally

```bash
git clone https://github.com/User0Dmj/smart-document-intelligence.git
cd smart-document-intelligence

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.

## How it works

1. **Extraction:** pypdf extracts text from each page. Image-only/scanned PDFs need OCR; OCR is intentionally outside this lightweight first version.
2. **Chunking:** page text is split into overlapping word windows, keeping source and page metadata.
3. **Indexing:** a TF-IDF vectorizer builds a sparse representation of the chunks.
4. **Retrieval:** the user query is vectorized and ranked with cosine similarity.
5. **Evidence display:** the interface shows the highest-ranked source passages with page numbers.

```text
PDF upload
   |
   v
Page-wise text extraction
   |
   v
Overlapping text chunks + page metadata
   |
   v
TF-IDF index
   |
   v
Query -> cosine-similarity ranking
   |
   v
Ranked passages with page citations
```

## Important scope note

This repository is a local document retrieval assistant. It does **not** generate free-form answers with a language model. This design keeps the initial implementation small, fast, auditable, and independent of paid APIs. A future optional generation layer could use a local model, but generated text should always be grounded in and cite the retrieved passages.

## Tests

```bash
pytest
```

The tests cover chunk boundaries, metadata preservation, ranking behaviour, and invalid input handling.

## Limitations

- Scanned PDFs without an embedded text layer are not supported.
- TF-IDF is lexical retrieval; it does not understand paraphrases as well as neural embeddings.
- Similarity scores are ranking signals, not calibrated probabilities.
- Retrieval quality depends on PDF text extraction and chunk size.

## Project status

**Implemented:** PDF text extraction, chunking, local TF-IDF retrieval, source-page display, Streamlit interface, and automated tests.

**Not implemented:** OCR, LLM-based answer generation, multi-user storage, and cloud deployment.

Maintained by [Djelti Ilyes](https://github.com/User0Dmj).
