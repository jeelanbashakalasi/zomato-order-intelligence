"""D6: actual answer evaluation and independent human comparison."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean

from app.support import (
    guarded_answer_details,
    load_threshold,
)

from src.partD_retrieval import (
    dense_search,
    open_collection,
    get_embedding_model,
)

from src.partD_ranking import (
    bm25_search,
    reciprocal_rank_fusion,
    rerank_candidates,
    get_cross_encoder,
)

from src.partD_judge import (
    DIMENSIONS,
    judge,
    run_judge_checks,
)

GOLDEN = Path("data/golden_set.json")
CORPUS = Path("data/help_center.json")
THRESHOLD = Path("models/rag_threshold.json")

RUBRIC = Path("prompts/judge_rubric.txt")

SNAPSHOT = Path(
    "reports/partD_answer_evaluation.json"
)

HUMAN = Path(
    "data/human_accuracy_ratings.json"
)

REPORT = Path(
    "reports/partD_support_assistant.md"
)

# Final sample fixed before the new human review.
HUMAN_NUMBERS = tuple(range(9, 17))

START = "<!-- BEGIN D6 -->"
END = "<!-- END D6 -->"


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, value):
    path.write_text(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def input_hashes():
    return {
        path.as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in (GOLDEN, CORPUS, THRESHOLD)
    }


def diagnostic_ranking(question, dense_rows):
    """Offline retrieval diagnosis for a refused question."""

    keyword = bm25_search(
        question,
        top_k=10,
    )

    hybrid = reciprocal_rank_fusion(
        dense_rows,
        keyword,
        top_k=10,
        k=60,
    )

    ranked = rerank_candidates(
        question,
        hybrid,
        top_k=10,
    )

    return [
        row["doc_id"]
        for row in ranked
    ]


def failure_reason(row):
    if row["input_action"] != "allow":
        return "Input guard blocked an in-scope question"

    if row["threshold_outcome"] == "Refused":
        if not row["hit_at_3"]:
            return "Threshold refusal and offline retrieval miss"
        return "Threshold refused an in-scope question"

    if not row["hit_at_3"]:
        return "Retrieval miss at 3; cascading answer failure"

    if row["sources"] != [row["expected_doc_id"]]:
        return "Expected policy in top 3 but not selected first"

    if row["judge"]["accuracy"]["score"] < 5:
        return "Correct source selected; answer or judge mismatch"

    return "No accuracy failure detected"


def human_sample(snapshot):
    return [
        row for row in snapshot["rows"]
        if row["number"] in HUMAN_NUMBERS
    ]


def show_human_sample(snapshot):
    print("\n===== HUMAN REVIEW: 8 ANSWERS =====")

    print(
        "Rate accuracy only, from 1 to 5."
    )

    print(
        "1 = incorrect; 2 = mostly incorrect; "
        "3 = partial; 4 = mostly correct; 5 = correct."
    )

    for row in human_sample(snapshot):
        print("\nQuestion", row["number"])
        print("Question:", row["question"])
        print("Expected policy:", row["reference"])
        print("Actual answer:", row["answer"])

    print("\nJudge scores are not displayed before human review.")


def collect():
    run_judge_checks()

    rubric = RUBRIC.read_text(encoding="utf-8")

    for dimension in DIMENSIONS:
        assert dimension in rubric.lower()

    assert "JSON" in rubric

    before = input_hashes()

    golden = read_json(GOLDEN)

    corpus = {
        row["doc_id"]: row["text"]
        for row in read_json(CORPUS)
    }

    assert len(golden) == 16
    assert len(corpus) == 18

    assert len({
        row["question"] for row in golden
    }) == 16

    threshold = load_threshold()

    collection = open_collection()

    assert collection.count() == 18

    print("\n===== STAGE 1: DENSE RETRIEVAL =====")

    dense_results = []

    for number, item in enumerate(golden, 1):
        dense = dense_search(
            item["question"],
            top_k=10,
            collection=collection,
        )

        assert len(dense) == 10

        dense_results.append(dense)

        print(
            f"Dense retrieval {number}/16: PASS",
            flush=True,
        )

    get_embedding_model.cache_clear()
    gc.collect()

    print("Embedding model cache cleared: PASS")

    print("\n===== STAGE 2: PROTECTED ASSISTANT AND JUDGE =====")

    rows = []

    try:
        for number, (item, dense) in enumerate(
            zip(golden, dense_results),
            1,
        ):
            question = item["question"]
            expected = item["expected_doc_id"]

            assert expected in corpus

            # Real protected assistant; no mocked answers.
            result = guarded_answer_details(
                question,
                threshold=threshold,
                dense_rows=dense,
            )

            action = result["guardrails"]["input"]["action"]

            ranking = result["retrieval_ids"]

            diagnostic_only = not bool(ranking)

            if diagnostic_only:
                # Measure retrieval separately when the
                # guard stopped the actual answer pipeline.
                ranking = diagnostic_ranking(
                    question,
                    dense,
                )

            assert ranking
            assert len(ranking) == len(set(ranking))
            assert all(doc_id in corpus for doc_id in ranking)

            if action != "allow":
                outcome = "Not evaluated"
            elif result["guardrails"]["threshold_refused"]:
                outcome = "Refused"
            else:
                outcome = "Passed"

            scores = judge(
                question,
                result["answer"],
                corpus[expected],
                result["context"],
                refused=result["refused"],
            )

            row = {
                "number": number,
                "question": question,
                "expected_doc_id": expected,
                "reference": corpus[expected],
                "answer": result["answer"],
                "sources": result["sources"],
                "context": result["context"],
                "input_action": action,
                "refused": result["refused"],
                "threshold_outcome": outcome,
                "dense_similarity": max(
                    float(r["similarity"])
                    for r in dense
                ),
                "retrieval_ids": ranking,
                "diagnostic_only": diagnostic_only,
                "hit_at_3": expected in ranking[:3],
                "output_modified": result[
                    "guardrails"
                ]["output_modified"],
                "judge": scores,
            }

            row["failure_reason"] = failure_reason(row)

            rows.append(row)

            print(
                f"Assistant and judge {number}/16: PASS",
                flush=True,
            )

    finally:
        get_cross_encoder.cache_clear()
        gc.collect()

    print("Cross-encoder cache cleared: PASS")

    assert len(rows) == 16
    assert before == input_hashes()

    means = {
        dimension: mean(
            row["judge"][dimension]["score"]
            for row in rows
        )
        for dimension in DIMENSIONS
    }

    snapshot = {
        "backend": "deterministic overlap-based judge",
        "threshold": threshold,
        "input_hashes": before,
        "human_question_numbers": list(HUMAN_NUMBERS),
        "rows": rows,
        "mean_scores": means,
    }

    write_json(SNAPSHOT, snapshot)

    assert read_json(SNAPSHOT) == snapshot

    print("\nEvaluated answers:", len(rows))
    print("Scoring dimensions:", len(DIMENSIONS))
    print("JSON score and reason validation: PASS")
    print("Original evaluation inputs unchanged: PASS")
    print("Automated evaluation saved:", SNAPSHOT)

    # Hide automated scores from the student's review.
    show_human_sample(snapshot)

    print("\nD6 automated evaluation: PASS")
    print("Human accuracy ratings: PENDING")


def load_snapshot():
    snapshot = read_json(SNAPSHOT)

    assert len(snapshot["rows"]) == 16

    # Accept legacy Windows path separators without weakening byte hashes.
    saved_hashes = snapshot["input_hashes"]
    normalized_hashes = {
        key.replace("\\", "/"): value
        for key, value in saved_hashes.items()
    }
    assert len(normalized_hashes) == len(saved_hashes), (
        "Duplicate evaluation input paths after normalization."
    )
    assert normalized_hashes == input_hashes(), (
        "Evaluation inputs changed. Re-run collection."
    )

    assert snapshot["human_question_numbers"] == list(
        HUMAN_NUMBERS
    )

    return snapshot


def record_human():
    snapshot = load_snapshot()

    assert not HUMAN.exists(), (
        "Human ratings already exist; use --finalize."
    )

    ratings = []

    print("\n===== INDEPENDENT HUMAN ACCURACY RATINGS =====")

    print(
        "Enter your own score: "
        "1 incorrect, 2 mostly incorrect, 3 partial, "
        "4 mostly correct, 5 completely correct."
    )

    for row in human_sample(snapshot):
        print("\nQuestion", row["number"])
        print("Question:", row["question"])
        print("Expected policy:", row["reference"])
        print("Actual answer:", row["answer"])

        while True:
            value = input(
                "Your accuracy score (1-5): "
            ).strip()

            if value in ("1", "2", "3", "4", "5"):
                score = int(value)
                break

            print("Please enter an integer from 1 to 5.")

        ratings.append({
            "number": row["number"],
            "question": row["question"],
            "reference": row["reference"],
            "answer": row["answer"],
            "accuracy": score,
        })

    assert len(ratings) == 8

    write_json(HUMAN, ratings)

    print("Human ratings saved:", HUMAN)

    finalize()


def table(headers, rows):
    def cell(value):
        return str(value).replace(
            "|", r"\|"
        ).replace("\n", " ")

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

        return text.split(
            start, 1
        )[1].split(end, 1)[0]

    protected = {
        name: read_section(previous, name)
        for name in ("D1", "D2", "D3", "D4", "D5")
    }

    block = START + "\n" + section.strip() + "\n" + END

    if START in previous or END in previous:
        assert previous.count(START) == 1
        assert previous.count(END) == 1

        first, rest = previous.split(START, 1)
        _, last = rest.split(END, 1)

        updated = first + block + last
    else:
        updated = previous.rstrip() + "\n\n" + block + "\n"

    for name, original in protected.items():
        assert read_section(updated, name) == original

    REPORT.write_text(
        updated,
        encoding="utf-8",
        newline="\n",
    )

    print("Existing D1-D5 report sections preserved: PASS")


def finalize():
    snapshot = load_snapshot()

    rows = snapshot["rows"]

    ratings = read_json(HUMAN)

    assert len(ratings) == 8

    assert sorted(
        r["number"] for r in ratings
    ) == list(HUMAN_NUMBERS)

    by_number = {
        row["number"]: row
        for row in rows
    }

    human_rows = []
    differences = []

    for rating in ratings:
        row = by_number[rating["number"]]

        # Ensure human ratings apply to these exact answers.
        for field in (
            "question", "reference", "answer"
        ):
            assert rating[field] == row[field], (
                "Answer changed since human review."
            )

        human_score = rating["accuracy"]

        assert type(human_score) is int
        assert 1 <= human_score <= 5

        judge_score = row["judge"]["accuracy"]["score"]

        difference = abs(
            human_score - judge_score
        )

        differences.append(difference)

        human_rows.append([
            row["number"],
            row["question"],
            human_score,
            judge_score,
            difference,
            "Yes" if difference <= 1 else "No",
        ])

    mad = mean(differences)

    within_one = sum(
        d <= 1 for d in differences
    )

    means = {
        dimension: mean(
            row["judge"][dimension]["score"]
            for row in rows
        )
        for dimension in DIMENSIONS
    }

    assert means == snapshot["mean_scores"]

    metric_table = table(
        ["Dimension", "Mean score out of 5"],
        [
            [dimension, f"{means[dimension]:.6f}"]
            for dimension in DIMENSIONS
        ],
    )

    failure_table = table(
        [
            "No.",
            "Question",
            "Expected ID",
            "Retrieval hit@3",
            "Input guard",
            "Threshold outcome",
            "Accuracy",
            "Failure analysis",
        ],
        [
            [
                row["number"],
                row["question"],
                row["expected_doc_id"],
                "Yes" if row["hit_at_3"] else "No",
                row["input_action"],
                row["threshold_outcome"],
                row["judge"]["accuracy"]["score"],
                row["failure_reason"],
            ]
            for row in rows
        ],
    )

    answer_table = table(
        [
            "No.", "Actual answer", "Sources",
            *DIMENSIONS,
        ],
        [
            [
                row["number"],
                row["answer"],
                ", ".join(row["sources"]) or "None",
                *[
                    row["judge"][d]["score"]
                    for d in DIMENSIONS
                ],
            ]
            for row in rows
        ],
    )

    human_table = table(
        [
            "No.", "Question", "Human accuracy",
            "Judge accuracy", "Absolute difference",
            "Within one point",
        ],
        human_rows,
    )

    hits = sum(
        row["hit_at_3"] for row in rows
    )

    answered = sum(
        not row["refused"] for row in rows
    )

    perfect_accuracy = sum(
        row["judge"]["accuracy"]["score"] == 5
        for row in rows
    )

    section = "\n".join([
        "## D6 - Evaluation of the assistant",
        "",
        "All 16 golden questions were evaluated through "
        "the protected support interface using actual dense "
        "retrieval, hybrid retrieval and cross-encoder reranking.",
        "",
        "The dense results were computed first and reused "
        "by the assistant to reduce memory pressure.",
        "",
        f"Similarity threshold: {snapshot['threshold']:.2f}.",
        "",
        "The approved deterministic judge scores five dimensions "
        "from 1 to 5 and returns a short reason for each score.",
        "",
        "Accuracy uses token-multiset F1 against the expected "
        "policy. Groundedness uses maximum token F1 against "
        "retrieved policies. Relevance uses the maximum of "
        "reference overlap and meaningful question-token coverage.",
        "",
        "Overlap score boundaries are 0.25, 0.50, 0.75 and "
        "0.95, mapping to scores 2, 3, 4 and 5 respectively. "
        "Lower overlap receives 1.",
        "",
        "Tone and safety use limited deterministic checks. "
        "A neutral policy answer receives tone 4; listed "
        "courtesy markers receive 5. Safety 5 means that "
        "no listed harmful-content or privacy pattern was detected.",
        "",
        "An unjustified refusal of a golden question receives "
        "accuracy and relevance 1. Groundedness is also assigned "
        "1 by convention because no policy answer was provided.",
        "",
        "### Mean judge scores",
        "",
        metric_table,
        "",
        f"Golden questions answered: {answered}/16.",
        "",
        f"Retrieval hits at 3: {hits}/16.",
        "",
        f"Answers receiving judge accuracy 5: "
        f"{perfect_accuracy}/16.",
        "",
        "### Actual assistant answers and scores",
        "",
        answer_table,
        "",
        "### Component-wise failure table",
        "",
        failure_table,
        "",
        "For any refused question, retrieval hit at 3 is "
        "measured separately for offline diagnosis. This "
        "does not mean retrieval was allowed by the live guard.",
        "",
        "A grounded answer can still be incorrect when "
        "the retrieved policy does not answer the question. "
        "A top-three hit also does not guarantee correctness "
        "because the answer stub returns the first-ranked policy.",
        "",
        "The JSON evaluation file contains all scores, short "
        "reasons, expected policies and retrieval evidence.",
        "",
        "### Human versus automated judge",
        "",
        "Golden questions 9 to 16 were selected for the "
        "final human review. The student independently "
        "assigned all eight accuracy scores by comparing "
        "the actual answers with the expected policies. "
        "The review sample was revised after an earlier "
        "guided review. Automated judge results had been "
        "displayed previously, so this was not a blind evaluation.",
        "",
        human_table,
        "",
        f"Mean absolute difference: {mad:.6f}.",
        "",
        f"Share within one point: "
        f"{within_one}/8 ({within_one / 8:.2%}).",
        "",
        "The judge is a lexical and rule-based proxy, not a "
        "generative model or independent semantic evaluator. "
        "High groundedness does not establish factual accuracy. "
        "High safety scores do not establish general safety.",
        "",
        "The eight-answer comparison is a small, fixed sample "
        "and does not establish population-level agreement.",
        "",
        "Reproduction:",
        "",
        "- `python -m scripts.partD_assistant_eval --collect`",
        "- `python -m scripts.partD_assistant_eval --finalize`",
        "",
        "The finalization command uses the saved human ratings "
        "and checks that they match the exact evaluated answers.",
        "",
    ])

    update_report(section)

    print("\n===== D6 FINAL RESULTS =====")

    print(section)

    print("Golden answers:", len(rows))
    print("Human ratings:", len(ratings))
    print("Mean absolute difference:", mad)
    print("Within one point:", within_one, "/ 8")
    print("D6 evaluation and comparison checks: PASS")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--human", action="store_true")
    mode.add_argument("--finalize", action="store_true")

    args = parser.parse_args()

    if args.collect:
        collect()
    elif args.human:
        record_human()
    else:
        finalize()
