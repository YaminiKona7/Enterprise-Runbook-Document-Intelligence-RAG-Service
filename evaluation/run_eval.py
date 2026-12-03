from __future__ import annotations

import json
from pathlib import Path

import httpx
from datasets import Dataset
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from app.config import get_settings


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "golden_dataset.jsonl"
RESULTS_PATH = ROOT / "evaluation" / "results.csv"


def main() -> None:
    settings = get_settings()
    examples = [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluation_rows = []
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=180) as client:
        for example in examples:
            response = client.post(
                "/query",
                json={"question": example["question"]},
            )
            response.raise_for_status()
            result = response.json()
            evaluation_rows.append(
                {
                    "user_input": example["question"],
                    "response": result["answer"],
                    "retrieved_contexts": result["retrieved_contexts"],
                    "reference": example["reference"],
                }
            )

    scores = evaluate(
        Dataset.from_list(evaluation_rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(
            ChatOllama(
                model=settings.chat_model,
                base_url=settings.ollama_base_url,
                temperature=0,
            )
        ),
        embeddings=LangchainEmbeddingsWrapper(
            OllamaEmbeddings(
                model=settings.embedding_model,
                base_url=settings.ollama_base_url,
            )
        ),
    )
    scores.to_pandas().to_csv(RESULTS_PATH, index=False)
    print(f"RAGAS results written to {RESULTS_PATH}")
    print(scores)


if __name__ == "__main__":
    main()
