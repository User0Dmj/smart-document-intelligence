import pytest

from src.retrieval import DocumentIndex, make_chunks, split_text


def test_split_text_returns_overlapping_chunks():
    words = [f"word{i}" for i in range(10)]
    chunks = split_text(" ".join(words), chunk_words=4, overlap_words=1)

    assert len(chunks) == 3
    assert chunks[0].split()[-1] == chunks[1].split()[0]


def test_split_text_empty_and_invalid_parameters():
    assert split_text("   ") == []
    with pytest.raises(ValueError):
        split_text("some text", chunk_words=0)
    with pytest.raises(ValueError):
        split_text("some text", chunk_words=4, overlap_words=4)


def test_make_chunks_preserves_page_metadata():
    chunks = make_chunks(
        ["The first page discusses machine learning.", "The second page discusses privacy."],
        source="sample.pdf",
        chunk_words=100,
        overlap_words=10,
    )

    assert [chunk.page for chunk in chunks] == [1, 2]
    assert all(chunk.source == "sample.pdf" for chunk in chunks)


def test_search_ranks_relevant_passage_first():
    chunks = make_chunks(
        [
            "The customer database stores billing records and payment history.",
            "The computer vision system detects scratches on metal surfaces.",
            "Payment history is used to calculate monthly billing totals.",
        ],
        source="manual.pdf",
        chunk_words=100,
        overlap_words=10,
    )
    index = DocumentIndex(chunks)

    hits = index.search("monthly billing payment history", top_k=2)

    assert hits
    assert hits[0].chunk.page in (1, 3)
    assert hits[0].score > 0


def test_index_rejects_empty_documents():
    with pytest.raises(ValueError):
        DocumentIndex([])
