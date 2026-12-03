from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from langsmith import Client, trace, tracing_context

if TYPE_CHECKING:
    from app.config import Settings


@lru_cache(maxsize=4)
def _get_client(api_key: str, endpoint: str | None) -> Client:
    return Client(api_key=api_key, api_url=endpoint)


@contextmanager
def trace_operation(
    settings: Settings,
    name: str,
    inputs: dict[str, Any],
) -> Iterator[None]:
    if not settings.langsmith_tracing:
        with tracing_context(enabled=False):
            yield
        return

    api_key = settings.langsmith_api_key
    if api_key is None or not api_key.get_secret_value().strip():
        raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING is enabled.")
    client = _get_client(api_key.get_secret_value(), settings.langsmith_endpoint)
    with tracing_context(
        enabled=True,
        client=client,
        project_name=settings.langsmith_project,
    ):
        with trace(
            name,
            run_type="chain",
            inputs=inputs,
            client=client,
            project_name=settings.langsmith_project,
        ):
            yield
