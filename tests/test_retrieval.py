from langchain_core.documents import Document

from app.retrieval import reciprocal_rank_fusion


def test_rrf_combines_rankings_and_deduplicates_chunks() -> None:
    shared = Document(page_content="shared", metadata={"chunk_id": "shared"})
    dense_only = Document(page_content="dense", metadata={"chunk_id": "dense"})
    lexical_only = Document(page_content="lexical", metadata={"chunk_id": "lexical"})

    fused = reciprocal_rank_fusion(
        [[shared, dense_only], [shared, lexical_only]],
        rrf_k=60,
    )

    assert [document.metadata["chunk_id"] for document in fused] == [
        "shared",
        "dense",
        "lexical",
    ]
