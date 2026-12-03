from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.pii import redact_text


def extract_documents(filename: str, content: bytes) -> list[Document]:
    extension = filename.lower().rsplit(".", maxsplit=1)[-1]
    if extension == "pdf":
        try:
            pages = PdfReader(BytesIO(content)).pages
            documents = [
                Document(page_content=text, metadata={"page": page_number})
                for page_number, page in enumerate(pages, start=1)
                if (text := page.extract_text())
            ]
        except PdfReadError as error:
            raise ValueError(f"Unable to read PDF: {error}") from error
    elif extension == "txt":
        try:
            text = content.decode("utf-8-sig").strip()
        except UnicodeDecodeError as error:
            raise ValueError("Text files must be UTF-8 encoded.") from error
        documents = [Document(page_content=text, metadata={"page": 1})] if text else []
    else:
        raise ValueError("Only PDF and TXT documents are supported.")

    if not documents:
        raise ValueError("No readable text was found in the document.")
    return documents


def chunk_documents(
    filename: str,
    documents: list[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[Document]:
    source_id = sha256(filename.casefold().encode("utf-8")).hexdigest()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    redacted_documents = [
        Document(
            page_content=redact_text(document.page_content),
            metadata=document.metadata.copy(),
        )
        for document in documents
    ]
    chunks = splitter.split_documents(redacted_documents)
    for chunk in chunks:
        chunk.metadata.update({"source": filename, "source_id": source_id})
        chunk.metadata["chunk_id"] = str(
            uuid5(
                NAMESPACE_URL,
                source_id
                + ":"
                + str(chunk.metadata.get("page", 1))
                + ":"
                + str(chunk.metadata.get("start_index", 0))
                + ":"
                + chunk.page_content,
            )
        )
    return chunks
