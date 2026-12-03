from contextlib import nullcontext

import pytest
from pydantic import SecretStr, ValidationError

import app.tracing as tracing
from app.config import Settings


def test_langsmith_tracing_is_disabled_by_default() -> None:
    settings = Settings(_env_file=None)

    assert settings.langsmith_tracing is False


def test_langsmith_tracing_requires_a_nonempty_api_key() -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY is required"):
        Settings(_env_file=None, langsmith_tracing=True)

    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY is required"):
        Settings(
            _env_file=None,
            langsmith_tracing=True,
            langsmith_api_key=SecretStr(" "),
        )


def test_trace_operation_groups_langchain_runs(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        langsmith_tracing=True,
        langsmith_api_key=SecretStr("test-key"),
        langsmith_project="test-project",
    )
    client = object()
    tracing_context_calls: list[dict[str, object]] = []
    trace_calls: list[dict[str, object]] = []

    def fake_tracing_context(**kwargs):
        tracing_context_calls.append(kwargs)
        return nullcontext()

    def fake_trace(name, **kwargs):
        trace_calls.append({"name": name, **kwargs})
        return nullcontext()

    monkeypatch.setattr(tracing, "_get_client", lambda api_key, endpoint: client)
    monkeypatch.setattr(tracing, "tracing_context", fake_tracing_context)
    monkeypatch.setattr(tracing, "trace", fake_trace)

    with tracing.trace_operation(settings, "Answer question", {"top_k": 3}):
        pass

    assert tracing_context_calls == [
        {"enabled": True, "client": client, "project_name": "test-project"}
    ]
    assert trace_calls == [
        {
            "name": "Answer question",
            "run_type": "chain",
            "inputs": {"top_k": 3},
            "client": client,
            "project_name": "test-project",
        }
    ]
