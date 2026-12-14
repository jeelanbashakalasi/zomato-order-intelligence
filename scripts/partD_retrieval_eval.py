"""D3: compare four retrieval strategies on the golden set."""

import gc
import json
import math
from pathlib import Path

from src.partD_retrieval import (
    MODEL_NAME,
    load_corpus,
    open_collection,
    dense_search,
    get_embedding_model,
)

from src.partD_ranking import (
    TOP_K,
    RRF_K,
    BM25_K1,
    BM25_B,
    CROSS_ENCODER_NAME,
    tokenize,
    bm25_search,
    reciprocal_rank_fusion,
    rerank_candidates,
    get_cross_encoder,
)

REPORT = Path("reports/partD_support_assistant.md")

START = "<!-- BEGIN D3 -->"
END = "<!-- END D3 -->"

METHODS = (
    "Dense",
    "BM25",
    "Hybrid",
    "Re-ranked",
)


def markdown_table(headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(map(cell, row)) + " |"
        )

    return "\n".join(lines)


def expected_rank(results, expected_doc_id):
    for rank, row in enumerate(results[:TOP_K], 1):
        if row["doc_id"] == expected_doc_id:
            return rank

    return None


def display_rank(rank):
    return "miss" if rank is None else str(rank)


def metrics(ranks):
    n = len(ranks)

    assert n == 16

    assert all(
        rank is None or 1 <= rank <= TOP_K
        for rank in ranks
    )

    hits = sum(
        rank is not None and rank <= 3
        for rank in ranks
    )

    reciprocal_sum = sum(
        1.0 / rank if rank is not None else 0.0
        for rank in ranks
    )

    return {
        "hits": hits,
        "hit_rate": hits / n,
        "mrr": reciprocal_sum / n,
        "misses": sum(rank is None for rank in ranks),
    }


def validate_ranking(rows, valid_ids, corpus_by_id):
    ids = [row["doc_id"] for row in rows]

    assert len(rows) <= TOP_K
    assert len(ids) == len(set(ids))
    assert set(ids).issubset(valid_ids)

    for row in rows:
        assert (
            row["indexed_text"]
            == corpus_by_id[row["doc_id"]]["indexed_text"]
        )


def contract_checks():
    assert tokenize("ZPOL-GC-04") == [
        "zpol", "gc", "04"
    ]

    assert tokenize("Refund, PAYMENT!") == [
        "refund", "payment"
    ]

    assert bm25_search("zzzxxyynonexistentword") == []

    dense = [
        {"doc_id": "A"},
        {"doc_id": "B"},
    ]

    bm25 = [
        {"doc_id": "B"},
        {"doc_id": "C"},
    ]

    fused = reciprocal_rank_fusion(dense, bm25)

    expected = {
        "A": 1 / 61,
        "B": 1 / 62 + 1 / 61,
        "C": 1 / 62,
    }

    assert [r["doc_id"] for r in fused] == [
        "B", "A", "C"
    ]

    for row in fused:
        assert math.isclose(
            row["rrf_score"],
            expected[row["doc_id"]],
            abs_tol=1e-12,
            rel_tol=0,
        )

    sample = metrics(
        [1, 2, 3, 4] + [None] * 12
    )

    assert sample["hits"] == 3
    assert sample["misses"] == 12

    assert math.isclose(
        sample["mrr"],
        (1 + 1/2 + 1/3 + 1/4) / 16,
        abs_tol=1e-12,
    )

    print("Tokenization, BM25, RRF and metric checks: PASS")


def update_report(section):
    previous = REPORT.read_text(encoding="utf-8")

    def read_section(text, name):
        start = f"<!-- BEGIN {name} -->"
        end = f"<!-- END {name} -->"

        assert text.count(start) == 1
        assert text.count(end) == 1

        return text.split(start, 1)[1].split(end, 1)[0]

    protected = {
        name: read_section(previous, name)
        for name in ("D1", "D2")
    }

    block = START + "\n" + section.strip() + "\n" + END

    if START in previous or END in previous:
        assert previous.count(START) == 1
        assert previous.count(END) == 1

        first, remainder = previous.split(START, 1)
        _, last = remainder.split(END, 1)

        content = first + block + last
    else:
        content = previous.rstrip() + "\n\n" + block + "\n"

    for name, original in protected.items():
        assert read_section(content, name) == original

    REPORT.write_text(
        content,
        encoding="utf-8",
        newline="\n",
    )

    print("Existing D1 and D2 sections preserved: PASS")


def main():
    corpus = load_corpus()
    corpus_by_id = {
        row["doc_id"]: row for row in corpus
    }

    valid_ids = set(corpus_by_id)

    golden = json.loads(
        Path("data/golden_set.json").read_text(
            encoding="utf-8"
        )
    )

    assert len(corpus) == 18
    assert len(golden) == 16

    assert all(
        row["expected_doc_id"] in valid_ids
        for row in golden
    )

    assert all(
        isinstance(row["question"], str)
        and row["question"].strip()
        for row in golden
    )

    contract_checks()

    collection = open_collection()
    assert collection.count() == 18

    evaluations = []

    print("\n===== STAGE 1: DENSE, BM25 AND HYBRID =====")

    for number, item in enumerate(golden, 1):
        question = item["question"]

        dense = dense_search(
            question,
            top_k=TOP_K,
            collection=collection,
        )

        bm25 = bm25_search(question, TOP_K)

        hybrid = reciprocal_rank_fusion(
            dense,
            bm25,
        )

        assert len(dense) == TOP_K
        assert len(hybrid) == TOP_K

        assert all(
            row["bm25_score"] > 0
            for row in bm25
        )

        for ranking in (dense, bm25, hybrid):
            validate_ranking(
                ranking,
                valid_ids,
                corpus_by_id,
            )

        evaluations.append({
            "number": number,
            "question": question,
            "expected_doc_id": item["expected_doc_id"],
            "rankings": {
                "Dense": dense,
                "BM25": bm25,
                "Hybrid": hybrid,
            },
        })

        print(
            f"Initial retrieval {number}/16: PASS",
            flush=True,
        )

    # Avoid keeping both transformer models cached.
    get_embedding_model.cache_clear()
    gc.collect()

    assert get_embedding_model.cache_info().currsize == 0

    print("Embedding model cache cleared: PASS")

    print("\n===== STAGE 2: CROSS-ENCODER RE-RANKING =====")

    for row in evaluations:
        hybrid = row["rankings"]["Hybrid"]

        reranked = rerank_candidates(
            row["question"],
            hybrid,
        )

        validate_ranking(
            reranked,
            valid_ids,
            corpus_by_id,
        )

        # Re-ranking must not add or remove candidates.
        assert len(reranked) == len(hybrid)

        assert {
            item["doc_id"] for item in reranked
        } == {
            item["doc_id"] for item in hybrid
        }

        row["rankings"]["Re-ranked"] = reranked

        row["ranks"] = {
            method: expected_rank(
                row["rankings"][method],
                row["expected_doc_id"],
            )
            for method in METHODS
        }

        print(
            f"Re-ranking {row['number']}/16: PASS",
            flush=True,
        )

    get_cross_encoder.cache_clear()
    gc.collect()

    print("Cross-encoder cache cleared: PASS")

    summary = {
        method: metrics([
            row["ranks"][method]
            for row in evaluations
        ])
        for method in METHODS
    }

    rank_table = markdown_table(
        [
            "No.",
            "Question",
            "Expected document",
            *METHODS,
        ],
        [
            [
                row["number"],
                row["question"],
                row["expected_doc_id"],
                *[
                    display_rank(row["ranks"][method])
                    for method in METHODS
                ],
            ]
            for row in evaluations
        ],
    )

    metrics_table = markdown_table(
        [
            "Retriever",
            "Hits@3",
            "Hit Rate@3",
            "MRR",
            "Misses@10",
        ],
        [
            [
                method,
                f"{summary[method]['hits']}/16",
                f"{summary[method]['hit_rate']:.6f}",
                f"{summary[method]['mrr']:.6f}",
                summary[method]["misses"],
            ]
            for method in METHODS
        ],
    )

    # Prefer Hit Rate@3, then MRR. On an exact tie,
    # prefer the simpler earlier-listed method.
    best = max(
        METHODS,
        key=lambda method: (
            summary[method]["hit_rate"],
            summary[method]["mrr"],
            -METHODS.index(method),
        ),
    )

    # Select the two most difficult observed questions.
    # A miss is treated as worse than rank 10.
    def difficulty(row):
        values = [
            rank if rank is not None else TOP_K + 1
            for rank in row["ranks"].values()
        ]

        return (
            max(values),
            sum(value > 3 for value in values),
            sum(values),
            -row["number"],
        )

    hardest = sorted(
        evaluations,
        key=difficulty,
        reverse=True,
    )[:2]

    failure_lines = [
        "### Failure-analysis evidence",
        "",
        "Two questions selected by worst observed rank, "
        "then number of methods outside the top three, "
        "then sum of ranks.",
        "",
    ]

    for row in hardest:
        expected = corpus_by_id[
            row["expected_doc_id"]
        ]

        question_tokens = set(
            tokenize(row["question"])
        )

        document_tokens = set(
            tokenize(expected["indexed_text"])
        )

        matched = sorted(
            question_tokens & document_tokens
        )

        unmatched = sorted(
            question_tokens - document_tokens
        )

        failure_lines.extend([
            f"#### Question {row['number']}",
            "",
            "Question: " + row["question"],
            "",
            "Expected policy: " + expected["indexed_text"],
            "",
            "Shared query tokens: "
            + (", ".join(matched) or "none"),
            "",
            "Query tokens absent from the expected policy: "
            + (", ".join(unmatched) or "none"),
            "",
            markdown_table(
                ["Retriever", "Expected rank", "Top 3 IDs"],
                [
                    [
                        method,
                        display_rank(row["ranks"][method]),
                        ", ".join(
                            result["doc_id"]
                            for result in
                            row["rankings"][method][:3]
                        ),
                    ]
                    for method in METHODS
                ],
            ),
            "",
        ])

    observed = {
        row["number"]: tuple(
            row["ranks"][method] for method in METHODS
        ) for row in evaluations
    }

    # Interpretation of the observed golden-set results.
    if (observed.get(5) == (5, None, 10, 9)
            and observed.get(10) == (1, None, 8, 3)):
        failure_lines.extend(
[   '### Failure analysis and interpretation',
    '',
    '#### Question 5 - Delivery partner not answering calls',
    '',
    'The main problem is vocabulary mismatch. The customer uses '
    "'delivery partner' and 'not picking up calls', whereas the policy "
    "uses 'rider' and 'cannot be reached'. BM25 misses the expected "
    'document because there is almost no meaningful exact-token '
    'overlap. Dense retrieval finds the correct policy at rank 5, but '
    'hybrid retrieval and cross-encoder reranking place it at ranks 10 '
    'and 9. None of the four retrievers fixes the top-three failure. A '
    'possible improvement is a synonym alias list or a query rewrite '
    "using 'rider cannot be reached'. This improvement has not been "
    'tested.',
    '',
    '#### Question 10 - Spoiled food complaint deadline',
    '',
    'The customer describes spoiled dal and asks when they can '
    "complain, while the policy uses the terms 'food quality "
    "complaints' and 'within 2 hours'. The missing exact terms and "
    'vocabulary mismatch explain the BM25 miss. Dense retrieval '
    'captures the semantic meaning and ranks the correct policy first. '
    'Hybrid retrieval lowers it to rank 8, but the cross-encoder '
    'improves it to rank 3. Dense and reranked retrieval therefore '
    'resolve the top-three failure.',
    '']
        )
    else:
        failure_lines.append(
            "Rankings changed; review the failure analysis."
        )

    section = "\n".join([
        "## D3 - Retrieval strategies and measurement",
        "",
        f"Dense embedding model: `{MODEL_NAME}`.",
        "",
        f"BM25 parameters: k1={BM25_K1}, b={BM25_B}.",
        "",
        "BM25 uses alphanumeric lowercase tokens, "
        "positive IDF, term frequency and document-length "
        "normalisation. Only positive-score documents "
        "are returned.",
        "",
        f"Hybrid retrieval: reciprocal rank fusion, k={RRF_K}, "
        "using the top 10 of each initial ranking. "
        "Ranks are one-based; absent documents contribute zero.",
        "",
        f"Cross-encoder: `{CROSS_ENCODER_NAME}`.",
        "",
        "The actual cross-encoder runs locally on CPU and "
        "reorders only the hybrid top 10. No reranking "
        "fallback is used.",
        "",
        "All methods use the same ID-prefixed policy strings "
        "and the same 16 golden questions.",
        "",
        "### Per-question expected-document ranks",
        "",
        "A miss means the expected document is absent "
        "from the returned top 10.",
        "",
        rank_table,
        "",
        "### Retrieval metric comparison",
        "",
        metrics_table,
        "",
        "Hit Rate@3 = number of golden questions with the "
        "expected document in ranks 1 to 3 divided by 16.",
        "",
        "MRR = mean reciprocal rank across all 16 questions; "
        "a miss contributes zero.",
        "",
        f"Selected retriever: **{best}**.",
        "",
        "Selection rule: highest Hit Rate@3, then highest "
        "MRR, then fixed method order (Dense, BM25, Hybrid, "
        "Re-ranked) for exact ties to prefer a simpler method.",
        "",
        "These results describe the supplied synthetic "
        "golden set, not independent real-world performance.",
        "",
        *failure_lines,
    ])

    update_report(section)

    print("\n===== D3 ACTUAL RESULTS =====")
    print(section)

    print("Evaluated questions:", len(evaluations))
    print("Compared retrievers:", len(METHODS))

    print(
        "Cross-encoder candidate pairs:",
        sum(
            len(row["rankings"]["Hybrid"])
            for row in evaluations
        ),
    )

    print("Selected retriever:", best)
    print("D3 retrieval and evaluation checks: PASS")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
