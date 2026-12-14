"""BM25, reciprocal rank fusion and cross-encoder ranking."""

import math
import random
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from src.partD_retrieval import (
    SEED,
    load_corpus,
    dense_search,
)

TOP_K = 10
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75

CROSS_ENCODER_NAME = (
    "cross-encoder/ms-marco-MiniLM-L2-v2"
)


def tokenize(text):
    """Lowercase alphanumeric tokens, including policy IDs."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Lightweight BM25 implementation with positive IDF."""

    def __init__(self, corpus):
        self.corpus = list(corpus)

        self.tokens = [
            tokenize(row["indexed_text"])
            for row in self.corpus
        ]

        self.term_counts = [
            Counter(tokens)
            for tokens in self.tokens
        ]

        self.lengths = [
            len(tokens)
            for tokens in self.tokens
        ]

        self.n_documents = len(self.corpus)

        assert self.n_documents > 0

        self.avg_length = (
            sum(self.lengths) / self.n_documents
        )

        self.document_frequency = Counter()

        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))

        self.idf = {
            term: math.log1p(
                (self.n_documents - df + 0.5)
                / (df + 0.5)
            )
            for term, df in self.document_frequency.items()
        }

    def search(self, question, top_k=TOP_K):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_tokens = tokenize(question)
        results = []

        for doc, counts, length in zip(
            self.corpus,
            self.term_counts,
            self.lengths,
        ):
            score = 0.0

            length_penalty = BM25_K1 * (
                1 - BM25_B
                + BM25_B * length / self.avg_length
            )

            for term in query_tokens:
                tf = counts.get(term, 0)

                if tf == 0:
                    continue

                score += self.idf[term] * (
                    tf * (BM25_K1 + 1)
                    / (tf + length_penalty)
                )

            if score > 0:
                results.append({
                    **doc,
                    "bm25_score": float(score),
                })

        results.sort(
            key=lambda row: (
                -row["bm25_score"],
                row["doc_id"],
            )
        )

        return results[:top_k]


@lru_cache(maxsize=1)
def get_bm25():
    return BM25Retriever(load_corpus())


def bm25_search(question, top_k=TOP_K):
    return get_bm25().search(question, top_k)


def reciprocal_rank_fusion(
    dense_rows,
    bm25_rows,
    top_k=TOP_K,
    k=RRF_K,
):
    """Combine ranks, not incompatible retrieval scores."""
    if top_k < 1 or k < 1:
        raise ValueError("top_k and k must be positive")

    documents = {}
    scores = {}
    ranks = {}

    for name, ranking in (
        ("dense", dense_rows[:TOP_K]),
        ("bm25", bm25_rows[:TOP_K]),
    ):
        seen = set()

        for rank, row in enumerate(ranking, 1):
            doc_id = row["doc_id"]

            assert doc_id not in seen
            seen.add(doc_id)

            documents.setdefault(doc_id, {}).update(row)

            scores[doc_id] = (
                scores.get(doc_id, 0.0)
                + 1.0 / (k + rank)
            )

            ranks.setdefault(doc_id, {})[
                name + "_rank"
            ] = rank

    fused = []

    for doc_id, score in scores.items():
        fused.append({
            **documents[doc_id],
            "rrf_score": float(score),
            "dense_rank": ranks[doc_id].get("dense_rank"),
            "bm25_rank": ranks[doc_id].get("bm25_rank"),
        })

    fused.sort(
        key=lambda row: (
            -row["rrf_score"],
            row["doc_id"],
        )
    )

    return fused[:top_k]


def hybrid_search(question, top_k=TOP_K, collection=None):
    dense_rows = dense_search(
        question,
        top_k=TOP_K,
        collection=collection,
    )

    bm25_rows = bm25_search(
        question,
        top_k=TOP_K,
    )

    return reciprocal_rank_fusion(
        dense_rows,
        bm25_rows,
        top_k=top_k,
    )


@lru_cache(maxsize=1)
def get_cross_encoder():
    """Load the verified small CPU cross-encoder lazily."""
    import torch
    from sentence_transformers import CrossEncoder

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    return CrossEncoder(
        CROSS_ENCODER_NAME,
        device="cpu",
        trust_remote_code=False,
        max_length=256,
    )


def rerank_candidates(question, candidates, top_k=TOP_K):
    """Reorder only the existing hybrid candidates."""
    if top_k < 1:
        raise ValueError("top_k must be positive")

    candidates = list(candidates[:TOP_K])

    if not candidates:
        return []

    model = get_cross_encoder()

    pairs = [
        (question, row["indexed_text"])
        for row in candidates
    ]

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=1,
            show_progress_bar=False,
        )
    )

    assert scores.shape == (len(candidates),)
    assert np.isfinite(scores).all()

    results = [
        {
            **row,
            "cross_encoder_score": float(score),
        }
        for row, score in zip(candidates, scores)
    ]

    results.sort(
        key=lambda row: (
            -row["cross_encoder_score"],
            row["doc_id"],
        )
    )

    return results[:top_k]
