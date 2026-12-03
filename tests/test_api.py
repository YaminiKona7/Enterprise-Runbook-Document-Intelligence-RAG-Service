from fastapi.testclient import TestClient
from langchain_core.documents import Document

import app.main as service


class FakeChatModel:
    def __init__(self, *, model: str, base_url: str, temperature: float) -> None:
        self.request_messages = []

    def invoke(self, messages: list[object]) -> object:
        self.request_messages = messages

        class Result:
            content = "Contact alice@example.com for help."

        return Result()


def test_query_redacts_pii_before_model_and_in_response(monkeypatch) -> None:
    captured_queries: list[str] = []
    document = Document(
        page_content="Use the health endpoint.",
        metadata={"source": "runbook.txt", "page": 2, "chunk_id": "chunk-1"},
    )

    def fake_search(query: str, top_k: int) -> list[Document]:
        captured_queries.append(query)
        return [document]

    monkeypatch.setattr(service.retriever, "search", fake_search)
    monkeypatch.setattr(service, "ChatOllama", FakeChatModel)

    response = TestClient(service.app).post(
        "/query",
        json={"question": "Can I email alex@example.com?", "top_k": 1},
    )

    assert response.status_code == 200
    assert captured_queries == ["Can I email [EMAIL]?"]
    assert "alice@example.com" not in response.text
    assert response.json()["answer"] == "Contact [EMAIL] for help."
    assert response.json()["citations"][0]["page"] == 2
