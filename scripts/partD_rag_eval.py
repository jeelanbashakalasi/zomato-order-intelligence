"""D4: calibrate the similarity guardrail and test grounded answers."""

import gc
import json
from pathlib import Path
from unittest.mock import patch

from src.partD_retrieval import (
    dense_search,
    open_collection,
    get_embedding_model,
    load_corpus,
)

from src.partD_ranking import get_cross_encoder

from app.support import (
    REFUSAL,
    THRESHOLDS,
    THRESHOLD_PATH,
    answer,
    answer_details,
    load_threshold,
    should_refuse,
    top_dense_similarity,
)

REPORT = Path("reports/partD_support_assistant.md")

START = "<!-- BEGIN D4 -->"
END = "<!-- END D4 -->"


def table(headers, rows):
    def cell(value):
        return str(value).replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    lines.extend(
        "| " + " | ".join(map(cell, row)) + " |"
        for row in rows
    )

    return "\n".join(lines)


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
        for name in ("D1", "D2", "D3")
    }

    block = START + "\n" + section.strip() + "\n" + END

    if START in previous or END in previous:
        assert previous.count(START) == 1
        assert previous.count(END) == 1

        first, remainder = previous.split(START, 1)
        _, last = remainder.split(END, 1)

        updated = first + block + last
    else:
        updated = previous.rstrip() + "\n\n" + block + "\n"

    for name, original in protected.items():
        assert read_section(updated, name) == original

    REPORT.write_text(
        updated, encoding="utf-8", newline="\n"
    )

    print("Existing D1-D3 report sections preserved: PASS")


def main():
    golden = json.loads(
        Path("data/golden_set.json").read_text(encoding="utf-8")
    )

    oos = json.loads(
        Path("data/oos_questions.json").read_text(encoding="utf-8")
    )

    assert len(golden) == 16
    assert len(oos) == 8

    assert sum(r["domain"] == "near" for r in oos) >= 3
    assert sum(r["domain"] == "far" for r in oos) >= 3
    assert all(r["domain"] in ("near", "far") for r in oos)

    questions = [
        {
            **row,
            "domain": "golden",
        }
        for row in golden
    ] + oos

    unique = {
        row["question"].strip().casefold()
        for row in questions
    }

    assert len(unique) == 24

    collection = open_collection()
    assert collection.count() == 18

    corpus = {
        row["doc_id"]: row["text"]
        for row in load_corpus()
    }

    assert all(
        row["expected_doc_id"] in corpus
        for row in golden
    )

    print("\n===== MEASURE DENSE SIMILARITY =====")

    # Measure once and reuse exactly the same scores
    # for all six candidate thresholds.
    for number, row in enumerate(questions, 1):
        dense = dense_search(
            row["question"],
            top_k=10,
            collection=collection,
        )

        assert len(dense) == 10

        row["dense_rows"] = dense
        row["similarity"] = top_dense_similarity(dense)

        print(
            f"{number}/24 | {row['domain']} | "
            f"{row['similarity']:.8f}",
            flush=True,
        )

    get_embedding_model.cache_clear()
    gc.collect()

    print("Embedding model cache cleared: PASS")

    results = []

    for threshold in THRESHOLDS:
        golden_answered = sum(
            row["domain"] == "golden"
            and not should_refuse(
                row["similarity"], threshold
            )
            for row in questions
        )

        oos_refused = sum(
            row["domain"] != "golden"
            and should_refuse(
                row["similarity"], threshold
            )
            for row in questions
        )

        correct = golden_answered + oos_refused

        results.append({
            "threshold": threshold,
            "golden_answered": golden_answered,
            "oos_refused": oos_refused,
            "correct": correct,
            "combined_rate": correct / 24,
        })

    # Maximise the integer correct count.
    # On ties choose the lower threshold.
    best = max(
        results,
        key=lambda row: (
            row["correct"],
            -row["threshold"],
        ),
    )

    threshold = best["threshold"]

    assert best["correct"] == max(
        r["correct"] for r in results
    )

    assert threshold == min(
        r["threshold"] for r in results
        if r["correct"] == best["correct"]
    )

    THRESHOLD_PATH.write_text(
        json.dumps(
            {
                "threshold": threshold,
                "selection": "maximum combined rate; lower on ties",
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    assert load_threshold() == threshold

    print("Threshold selection and persistence: PASS")

    # Boundary and refusal contract checks.
    assert not should_refuse(threshold, threshold)
    assert should_refuse(threshold - 0.000001, threshold)

    with patch(
        "app.support.dense_search",
        return_value=[{"similarity": 0.0}],
    ), patch(
        "app.support.rerank_candidates",
        side_effect=AssertionError("Refusal must not rerank"),
    ), patch(
        "app.support.generate_stub",
        side_effect=AssertionError("Refusal must not generate"),
    ), patch(
        "app.support.open_collection",
        return_value=collection,
    ):
        assert answer("Refusal contract test") == REFUSAL

    print("Exact refusal and no-generation contract: PASS")

    metric_table = table(
        [
            "Threshold",
            "Golden answered",
            "Golden answered share",
            "OOS refused",
            "OOS refused share",
            "Combined correct",
            "Combined rate",
        ],
        [
            [
                f"{r['threshold']:.2f}",
                f"{r['golden_answered']}/16",
                f"{r['golden_answered']/16:.6f}",
                f"{r['oos_refused']}/8",
                f"{r['oos_refused']/8:.6f}",
                f"{r['correct']}/24",
                f"{r['combined_rate']:.6f}",
            ]
            for r in results
        ],
    )

    question_table = table(
        [
            "Question",
            "Domain",
            "Top dense document",
            "Cosine similarity",
            "Selected-threshold decision",
        ],
        [
            [
                row["question"],
                row["domain"],
                row["dense_rows"][0]["doc_id"],
                f"{row['similarity']:.8f}",
                "Refused" if should_refuse(
                    row["similarity"], threshold
                ) else "Answered",
            ]
            for row in questions
        ],
    )

    # Test one actual accepted golden question and
    # one actual refused OOS question, where available.
    samples = []

    for domain, refused in (
        ("golden", False),
        ("oos", True),
    ):
        row = next(
            (
                r for r in questions
                if (
                    (r["domain"] == "golden")
                    == (domain == "golden")
                )
                and should_refuse(
                    r["similarity"], threshold
                ) == refused
            ),
            None,
        )

        if row is None:
            print("No sample for:", domain, refused)
            continue

        detail = answer_details(
            row["question"],
            dense_rows=row["dense_rows"],
            threshold=threshold,
        )

        assert detail["refused"] == refused

        if refused:
            assert detail["answer"] == REFUSAL
            assert detail["sources"] == []
        else:
            assert len(detail["sources"]) == 1

            doc_id = detail["sources"][0]

            assert detail["answer"] == corpus[doc_id]

            assert detail["retrieval_ids"][0] == doc_id

        samples.append([
            row["question"],
            detail["answer"],
            ", ".join(detail["sources"]) or "None",
            detail["refused"],
        ])

    get_cross_encoder.cache_clear()
    gc.collect()

    sample_table = table(
        ["Question", "Actual answer", "Sources", "Refused"],
        samples,
    )

    section = "\n".join([
        "## D4 - Grounded answers and similarity threshold",
        "",
        "The selected D3 retriever is cross-encoder "
        "reranked hybrid retrieval.",
        "",
        "The RAG prompt contains a policy-assistant role, "
        "the required grounding instruction, the top three "
        "retrieved policy strings and the customer question.",
        "",
        "The approved deterministic answer stub returns "
        "the top retrieved policy text verbatim. It does "
        "not perform generative LLM inference.",
        "",
        "The guardrail uses the maximum dense cosine similarity "
        "computed as 1 minus Chroma cosine distance, not the "
        "RRF or cross-encoder score.",
        "",
        "### Threshold sweep",
        "",
        metric_table,
        "",
        f"Selected threshold: **{threshold:.2f}**.",
        "",
        f"Combined correct behaviour: "
        f"{best['correct']}/24 "
        f"({best['combined_rate']:.2%}).",
        "",
        "Selection maximises combined correct behaviour; "
        "ties are resolved using the lower threshold.",
        "",
        "A threshold that is too low risks answering "
        "unsupported questions using irrelevant policies. "
        "A threshold that is too high risks refusing valid "
        "customer questions.",
        "",
        "This sweep measures acceptance and refusal decisions, "
        "not factual answer accuracy. Answer quality is "
        "evaluated separately in D6.",
        "",
        "The threshold is calibrated on these 24 questions; "
        "the resulting rate is not an independent "
        "generalisation estimate.",
        "",
        "### Per-question similarity and decision",
        "",
        question_table,
        "",
        "### Actual grounded-answer examples",
        "",
        sample_table,
        "",
        "Exact refusal message:",
        "",
        REFUSAL,
        "",
        "A controlled low-similarity test verifies that "
        "refusal returns the exact message without invoking "
        "the reranker or answer generator.",
        "",
        "Reproduction: `python -m scripts.partD_rag_eval`.",
        "",
    ])

    update_report(section)

    print("\n===== D4 ACTUAL RESULTS =====")
    print(section)

    print("Golden questions:", len(golden))
    print("OOS questions:", len(oos))
    print("Thresholds evaluated:", len(results))
    print("Actual answer samples:", len(samples))
    print("Selected threshold:", threshold)
    print("D4 evaluation checks: PASS")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
