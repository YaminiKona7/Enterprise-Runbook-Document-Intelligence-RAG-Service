# Enterprise Runbook & Document Intelligence RAG Service

A local-first FastAPI service for querying technical runbooks. It combines Qdrant
dense retrieval with BM25 keyword search, Reciprocal Rank Fusion (RRF), and a
cross-encoder reranker. Uploaded text and questions are PII-redacted before
embedding or generation, and responses include source citations.

## Requirements

- Python 3.11 or newer
- Docker Desktop (for Qdrant)
- Ollama for local chat and embedding models
- Downloaded models: `llama3.2`, `nomic-embed-text`, and
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (the cross-encoder is downloaded by
  Sentence Transformers on first use)

Install Ollama from [ollama.com/download](https://ollama.com/download), start
it, and download the Ollama models:

```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
```

From this project directory, create the Python environment, install dependencies,
and start Qdrant:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
docker compose up -d qdrant
Copy-Item .env.example .env
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` to try the API.

## Interactive Streamlit UI

Install the optional UI dependency and start the chat interface in a second
terminal from the project directory:

```powershell
python -m pip install -e ".[ui]"
streamlit run streamlit_app.py
```

Open the Streamlit URL shown in the terminal (usually
`http://localhost:8501`). Upload a PDF or UTF-8 TXT runbook in the sidebar,
click **Index runbook**, then ask a question in the chat box. Answers include
source references and expandable retrieved excerpts. The UI connects to the API
at `http://127.0.0.1:8000` by default; set `RUNBOOK_API_URL` to use another API
address.

## API walkthrough

1. `POST /documents` with a PDF or UTF-8 TXT file as multipart field `file`.
   Try `examples/sample-runbook.txt` first.
2. `POST /query` with JSON such as:

   ```json
   {
     "question": "How do I restart the service after a failed deployment?",
     "top_k": 5
   }
   ```

3. Inspect `answer`, `citations`, and `retrieved_contexts` in the response.
4. `GET /health` checks the Qdrant and Ollama connections.

The Qdrant collection and BM25 snapshot are local development resources. The
BM25 index is rebuilt from the Qdrant collection when the API starts. Uploaded
documents are split and indexed after PII redaction. Source filenames and page
numbers are retained for citations.

## How processing works

On upload, FastAPI extracts text, redacts common PII patterns, and splits the
text into 900-character chunks with 120 characters of overlap. Ollama's
`nomic-embed-text` model embeds each chunk; Qdrant stores the vectors and chunk
metadata, while BM25 supports keyword retrieval.

For a question, the service redacts common PII patterns and searches Qdrant and
BM25. Reciprocal Rank Fusion combines those results, and a cross-encoder
reranker sorts candidates by relevance. The top results are sent with the
question to Ollama's `llama3.2` model, which generates an answer from the
provided excerpts. The API returns the answer, citations, and excerpts.

## Optional LangSmith tracing

LangSmith tracing is off by default. To enable it, create a LangSmith API key,
then set these values in `.env`:

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=enterprise-runbook-rag
```

Restart FastAPI after changing `.env`. Traces group each document-indexing or
question-answering operation and include nested LangChain model and embedding
runs. A custom `LANGSMITH_ENDPOINT` can be set for a self-hosted or regional
instance.

Tracing sends data to the configured LangSmith service. Questions are redacted
before tracing, and uploaded text is redacted before embedding; however, traces
can include those redacted excerpts, prompts, model outputs, document names, and
other run metadata. Pattern-based redaction is not guaranteed to remove all
sensitive data. Only enable tracing if your data-handling policy allows it.

## Evaluation

Edit `evaluation/golden_dataset.jsonl` with representative operational
questions and reference answers. Each JSONL row must contain `question` and
`reference`. With the API running, run:

```powershell
python -m pip install -e ".[evaluation]"
python evaluation/run_eval.py
```

The script calls the running service for answers and retrieved contexts, then
uses RAGAS with the local Ollama chat and embedding models to score faithfulness,
answer relevancy, context precision, and context recall. Results are written to
`evaluation/results.csv` (ignored by Git). Scores are diagnostic signals, not a
substitute for reviewing representative examples.

## Configuration and limitations

Copy `.env.example` to `.env` and adjust model names, service URLs, upload size,
retrieval depth, and cross-encoder settings as needed. Keep this local service
on a trusted network: authentication, authorization, tenant isolation, and
production secret management are intentionally outside this learning starter.
PII redaction is pattern-based and cannot guarantee detection of every sensitive
value. The cross-encoder model may need an initial download from Hugging Face.
Scanned/image-only PDFs need OCR, which is not included.

Run tests with `python -m pytest`.

The chat UI displays prior messages, but each question is sent to the API
independently; earlier messages are not included in the model prompt. Include
the relevant context in follow-up questions. If no relevant chunks are found,
the API returns a no-results response without calling the chat model.
