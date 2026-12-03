from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from app.config import Settings


class Reranker(Protocol):
    def predict(self, sentences: list[tuple[str, str]]) -> list[float]: ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    rrf_k: int = 60,
) -> list[Document]:
    scores: dict[str, float] = defaultdict(float)
    documents: dict[str, Document] = {}
    for ranked_list in ranked_lists:
        for rank, document in enumerate(ranked_list, start=1):
            chunk_id = str(document.metadata["chunk_id"])
            scores[chunk_id] += 1 / (rrf_k + rank)
            documents[chunk_id] = document
    return sorted(
        documents.values(),
        key=lambda document: scores[document.metadata["chunk_id"]],
        reverse=True,
    )


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        client: QdrantClient | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.client = client or QdrantClient(url=settings.qdrant_url)
        self.embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
        self.vector_store: QdrantVectorStore | None = None
        self.lexical_retriever: BM25Retriever | None = None
        self._reranker = reranker

    def _get_vector_store(self) -> QdrantVectorStore:
        if self.vector_store is None:
            self.vector_store = QdrantVectorStore.from_existing_collection(
                embedding=self.embeddings,
                collection_name=self.settings.qdrant_collection,
                url=self.settings.qdrant_url,
            )
        return self.vector_store

    def _refresh_lexical_index(self) -> None:
        if not self.client.collection_exists(self.settings.qdrant_collection):
            self.lexical_retriever = None
            return
        documents = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.settings.qdrant_collection,
                with_payload=True,
                with_vectors=False,
                limit=1000,
                offset=offset,
            )
            for point in points:
                payload = point.payload or {}
                metadata = payload.get("metadata", {})
                text = payload.get("page_content")
                if text and "chunk_id" in metadata:
                    documents.append(Document(page_content=text, metadata=metadata))
            if offset is None:
                break
        self.lexical_retriever = (
            BM25Retriever.from_documents(
                documents,
                k=self.settings.retrieval_candidates,
            )
            if documents
            else None
        )

    def index(self, documents: list[Document]) -> int:
        if not documents:
            return 0
        if self.client.collection_exists(self.settings.qdrant_collection):
            source_id = documents[0].metadata["source_id"]
            self.client.delete(
                collection_name=self.settings.qdrant_collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="metadata.source_id",
                                match=models.MatchValue(value=source_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
            self._get_vector_store().add_documents(
                documents,
                ids=[document.metadata["chunk_id"] for document in documents],
            )
        else:
            self.vector_store = QdrantVectorStore.from_documents(
                documents,
                embedding=self.embeddings,
                collection_name=self.settings.qdrant_collection,
                url=self.settings.qdrant_url,
                ids=[document.metadata["chunk_id"] for document in documents],
            )
        self._refresh_lexical_index()
        return len(documents)

    def _rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        if not self.settings.reranker_enabled:
            return documents[:top_k]
        if self._reranker is None:
            self._reranker = CrossEncoder(self.settings.cross_encoder_model)
        scores = self._reranker.predict(
            [(query, document.page_content) for document in documents]
        )
        ranked = sorted(
            zip(scores, documents, strict=True),
            key=lambda item: float(item[0]),
            reverse=True,
        )
        return [document for _, document in ranked[:top_k]]

    def search(self, query: str, top_k: int) -> list[Document]:
        if not self.client.collection_exists(self.settings.qdrant_collection):
            return []
        candidates = self.settings.retrieval_candidates
        dense = self._get_vector_store().similarity_search(query, k=candidates)
        if self.lexical_retriever is None:
            self._refresh_lexical_index()
        lexical = (
            self.lexical_retriever.invoke(query)
            if self.lexical_retriever is not None
            else []
        )
        fused = reciprocal_rank_fusion([dense, lexical], self.settings.rrf_k)
        return self._rerank(query, fused, top_k)
