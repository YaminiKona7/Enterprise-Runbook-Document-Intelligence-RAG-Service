import pytest

from app.ingestion import chunk_documents, extract_documents


def test_extracts_txt_and_rejects_non_utf8() -> None:
    documents = extract_documents("runbook.txt", b"Restart the service.")

    assert documents[0].page_content == "Restart the service."
    assert documents[0].metadata["page"] == 1
    with pytest.raises(ValueError, match="UTF-8"):
        extract_documents("runbook.txt", b"\xff")


def test_chunks_preserve_source_and_redact_before_indexing() -> None:
    chunks = chunk_documents(
        "runbook.txt",
        extract_documents("runbook.txt", b"Contact ops@example.com to restart service."),
        chunk_size=20,
        chunk_overlap=0,
    )

    assert chunks
    assert all("ops@example.com" not in chunk.page_content for chunk in chunks)
    assert all(chunk.metadata["source"] == "runbook.txt" for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)
