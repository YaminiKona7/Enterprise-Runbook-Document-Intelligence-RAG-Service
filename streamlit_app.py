from __future__ import annotations

import os

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("RUNBOOK_API_URL", "http://127.0.0.1:8000")
SUGGESTED_QUESTIONS = [
    "How do I restart the service after a failed deployment?",
    "What should I check if the health endpoint fails?",
    "When is it safe to roll back a release?",
]

st.set_page_config(
    page_title="Runbook Assistant",
    page_icon="📚",
    layout="wide",
)


def _set_suggested_question(question: str) -> None:
    st.session_state["chat_input"] = question


def _error_detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return response.text or f"Request failed with status {response.status_code}."
    if isinstance(detail, str):
        return detail
    return f"Request failed with status {response.status_code}."


st.title("📚 Runbook Assistant")
st.caption("Ask questions about your operational runbooks and get answers with source references.")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

with st.sidebar:
    st.header("Your documents")
    api_url = st.text_input("API URL", value=DEFAULT_API_URL).rstrip("/")
    uploaded_file = st.file_uploader(
        "Upload a runbook",
        type=["pdf", "txt"],
        max_upload_size=20,
        help="PDF and UTF-8 text files are supported.",
    )
    if st.button("Index runbook", type="primary", disabled=uploaded_file is None):
        try:
            with st.spinner("Reading and indexing your runbook..."):
                response = httpx.post(
                    f"{api_url}/documents",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type or "application/octet-stream",
                        )
                    },
                    timeout=300,
                )
            if response.is_success:
                result = response.json()
                st.session_state["last_indexed"] = result
                st.success(
                    f"Indexed {result['source']} "
                    f"({result['chunks_indexed']} text chunks). Ready for questions."
                )
            else:
                st.error(_error_detail(response))
        except httpx.RequestError as error:
            st.error(f"Could not connect to the API at {api_url}: {error}")
        except (ValueError, KeyError) as error:
            st.error(f"The API returned an unexpected upload response: {error}")

    st.divider()
    try:
        health_response = httpx.get(f"{api_url}/health", timeout=5)
        if health_response.is_success:
            st.success("API and local services are connected.")
        else:
            st.warning(f"API health check failed: {_error_detail(health_response)}")
    except httpx.RequestError:
        st.warning("API is unavailable. Start the FastAPI service and try again.")

if "last_indexed" not in st.session_state and not st.session_state["messages"]:
    st.info("Start by uploading a PDF or TXT runbook in the sidebar. Then ask a question here.")

st.subheader("Ask your runbook")
st.write("Choose a suggested question or type your own below.")

suggestion_columns = st.columns(len(SUGGESTED_QUESTIONS))
for column, question in zip(suggestion_columns, SUGGESTED_QUESTIONS, strict=True):
    column.button(
        question,
        key=f"suggest-{SUGGESTED_QUESTIONS.index(question)}",
        on_click=_set_suggested_question,
        args=(question,),
        use_container_width=True,
    )

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            citations = message.get("citations", [])
            contexts = message.get("retrieved_contexts", [])
            if citations:
                source_labels = [
                    f"{citation['source']} (page {citation['page']})"
                    for citation in citations
                ]
                st.caption("Sources: " + "; ".join(source_labels))
            for excerpt_index, excerpt in enumerate(contexts):
                citation = citations[excerpt_index] if excerpt_index < len(citations) else None
                label = (
                    f"{citation['source']} — page {citation['page']}"
                    if citation
                    else f"Retrieved excerpt {excerpt_index + 1}"
                )
                with st.expander(f"View source excerpt: {label}"):
                    st.text(excerpt)

question = st.chat_input("Ask a question about your runbooks", key="chat_input")
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    try:
        with st.spinner("Searching your runbooks and preparing an answer..."):
            response = httpx.post(
                f"{api_url}/query",
                json={"question": question},
                timeout=300,
            )
        if response.is_success:
            result = response.json()
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "citations": result.get("citations", []),
                    "retrieved_contexts": result.get("retrieved_contexts", []),
                }
            )
        else:
            st.session_state["messages"].append(
                {"role": "assistant", "content": f"**Request failed:** {_error_detail(response)}"}
            )
    except httpx.RequestError as error:
        st.session_state["messages"].append(
            {"role": "assistant", "content": f"**Could not connect to the API:** {error}"}
        )
    except (ValueError, KeyError) as error:
        st.session_state["messages"].append(
            {"role": "assistant", "content": f"**Unexpected API response:** {error}"}
        )
    st.rerun()
