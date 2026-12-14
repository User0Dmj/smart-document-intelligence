from __future__ import annotations

from io import BytesIO

import streamlit as st
from pypdf import PdfReader

from src.retrieval import DocumentIndex, make_chunks

st.set_page_config(
    page_title="Smart Document Intelligence",
    page_icon="📄",
    layout="wide",
)

st.title("Smart Document Intelligence")
st.caption("Local PDF search with traceable source passages — no paid API required.")

with st.sidebar:
    st.header("How it works")
    st.write(
        "Upload a text-based PDF, ask a question, and inspect the most relevant "
        "passages with their page numbers."
    )
    st.info(
        "This version retrieves evidence passages. It does not generate "
        "free-form answers or use a cloud language model."
    )

uploaded_file = st.file_uploader("Choose a PDF document", type=["pdf"])

if uploaded_file is None:
    st.markdown(
        """
        ### Start with a document

        1. Upload a PDF using the control above.
        2. Wait for page-wise text extraction and indexing.
        3. Enter a question or a few search terms.
        4. Review the matching passages and original page numbers.
        """
    )
    st.stop()

file_bytes = uploaded_file.getvalue()
if not file_bytes:
    st.error("The uploaded file is empty.")
    st.stop()

if (
    st.session_state.get("indexed_file_name") != uploaded_file.name
    or st.session_state.get("indexed_file_bytes") != file_bytes
):
    try:
        reader = PdfReader(BytesIO(file_bytes))
        page_texts = [page.extract_text() or "" for page in reader.pages]
        chunks = make_chunks(page_texts, source=uploaded_file.name)
        if not chunks:
            st.error(
                "No selectable text was found. This may be a scanned PDF; "
                "OCR is not included in this lightweight version."
            )
            st.stop()

        st.session_state["document_index"] = DocumentIndex(chunks)
        st.session_state["indexed_file_name"] = uploaded_file.name
        st.session_state["indexed_file_bytes"] = file_bytes
        st.session_state["page_count"] = len(page_texts)
    except Exception as exc:
        st.error(f"Could not read or index this PDF: {exc}")
        st.stop()

index = st.session_state["document_index"]
st.success(
    f"Indexed **{uploaded_file.name}** — "
    f"{st.session_state['page_count']} pages, {len(index.chunks)} text chunks."
)

question = st.text_input(
    "What would you like to find?",
    placeholder="e.g. What does the document say about data privacy?",
)

top_k = st.slider("Number of passages", min_value=1, max_value=8, value=4)

if question.strip():
    hits = index.search(question, top_k=top_k)
    if not hits:
        st.warning(
            "No matching passage was found. Try different wording or more specific terms."
        )
    else:
        st.subheader("Relevant source passages")
        for rank, hit in enumerate(hits, start=1):
            with st.container(border=True):
                st.markdown(
                    f"**{rank}. {hit.chunk.source} — page {hit.chunk.page}**"
                )
                st.caption(f"TF-IDF cosine similarity: {hit.score:.3f}")
                st.write(hit.chunk.text)
else:
    st.info("Enter a question or search phrase to retrieve relevant passages.")
