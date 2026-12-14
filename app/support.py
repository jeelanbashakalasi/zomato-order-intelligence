"""Grounded policy answers with a dense similarity guardrail."""

import json
import math
from pathlib import Path

from src.partD_retrieval import (
    dense_search,
    open_collection,
)

from src.partD_ranking import (
    bm25_search,
    reciprocal_rank_fusion,
    rerank_candidates,
)

PROMPT_PATH = Path("prompts/rag_answer.txt")
THRESHOLD_PATH = Path("models/rag_threshold.json")

THRESHOLDS = (
    0.25, 0.30, 0.35,
    0.40, 0.45, 0.50,
)

REFUSAL = (
    "I don't have information about that. "
    "Please contact support."
)


def load_threshold():
    config = json.loads(
        THRESHOLD_PATH.read_text(encoding="utf-8")
    )

    threshold = float(config["threshold"])

    assert threshold in THRESHOLDS

    return threshold


def top_dense_similarity(rows):
    if not rows:
        return -1.0

    score = max(float(row["similarity"]) for row in rows)

    assert math.isfinite(score)

    return score


def should_refuse(similarity, threshold):
    """Equality is accepted; only lower scores are refused."""
    return similarity < threshold


def build_prompt(question, context_rows):
    template = PROMPT_PATH.read_text(encoding="utf-8")

    context = "\n".join(
        row["indexed_text"] for row in context_rows
    )

    return template.format(
        context=context,
        question=question,
    )


def generate_stub(prompt, top_policy):
    """Official deterministic fallback: return top policy verbatim."""
    assert top_policy["indexed_text"] in prompt

    prefix = top_policy["doc_id"] + ": "

    assert top_policy["indexed_text"].startswith(prefix)

    return top_policy["indexed_text"][len(prefix):]


def answer_details(
    question,
    *,
    threshold=None,
    collection=None,
    dense_rows=None,
):
    """Return answer and structured retrieval evidence."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be non-empty text")

    if threshold is None:
        threshold = load_threshold()

    assert threshold in THRESHOLDS

    if dense_rows is None:
        if collection is None:
            collection = open_collection()

        dense_rows = dense_search(
            question,
            top_k=10,
            collection=collection,
        )

    similarity = top_dense_similarity(dense_rows)

    # Apply the guardrail before BM25, reranking or generation.
    if should_refuse(similarity, threshold):
        return {
            "answer": REFUSAL,
            "refused": True,
            "sources": [],
            "context": [],
            "retrieval_ids": [],
            "top_dense_similarity": similarity,
            "threshold": threshold,
        }

    keyword_rows = bm25_search(question, top_k=10)

    hybrid = reciprocal_rank_fusion(
        dense_rows,
        keyword_rows,
        top_k=10,
        k=60,
    )

    reranked = rerank_candidates(
        question,
        hybrid,
        top_k=10,
    )

    assert reranked, "No candidates after reranking"

    context_rows = reranked[:3]

    prompt = build_prompt(question, context_rows)

    response = generate_stub(prompt, context_rows[0])

    return {
        "answer": response,
        "refused": False,
        "sources": [context_rows[0]["doc_id"]],
        "context": [
            row["indexed_text"] for row in context_rows
        ],
        "retrieval_ids": [
            row["doc_id"] for row in reranked
        ],
        "top_dense_similarity": similarity,
        "threshold": threshold,
    }


def answer(question):
    """Public callable returning only the answer text."""
    return guarded_answer_details(question)["answer"]


def guarded_answer_details(question, **kwargs):
    """Protected support interface for the public answer and API."""
    from guardrails.input_guard import input_guard
    from guardrails.output_guard import filter_output

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be non-empty text")

    decision = input_guard(question)

    input_decision = {
        key: value
        for key, value in decision.items()
        if key != "message"
    }

    if decision["action"] != "allow":
        response = filter_output(decision["message"])

        return {
            "answer": response,
            "refused": True,
            "sources": [],
            "context": [],
            "retrieval_ids": [],
            "top_dense_similarity": None,
            "threshold": None,
            "guardrails": {
                "input": input_decision,
                "output_modified": response != decision["message"],
                "threshold_refused": False,
            },
        }

    # The existing D4 retrieval function remains unchanged.
    result = dict(answer_details(question, **kwargs))

    original = result["answer"]
    filtered = filter_output(original)

    result["answer"] = filtered

    result["guardrails"] = {
        "input": input_decision,
        "output_modified": filtered != original,
        "threshold_refused": bool(result["refused"]),
    }

    return result
