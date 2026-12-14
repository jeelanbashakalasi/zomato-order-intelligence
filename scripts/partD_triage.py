"""D1: reproducible zero-shot and few-shot evaluation."""

from pathlib import Path
import json
import random
import re

import pandas as pd

from app.triage import (
    LABELS,
    classify_ticket,
    parse_category,
    render_prompt,
)

SEED = 42
random.seed(SEED)

REPORT = Path("reports/partD_support_assistant.md")
START = "<!-- BEGIN D1 -->"
END = "<!-- END D1 -->"


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(map(str, headers)) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(map(str, row)) + " |"
        )

    return "\n".join(lines)


def validate_prompts(zero, few, evaluation, tickets):
    required = (
        "ROLE:",
        "TASK:",
        "ALLOWED LABELS:",
        "CONSTRAINTS:",
        "OUTPUT FORMAT:",
        "CUSTOMER TICKET:",
    )

    for prompt in (zero, few):
        assert all(part in prompt for part in required)
        assert all(label in prompt for label in LABELS)
        assert prompt.count("{text}") == 1
        assert "exactly one" in prompt

    assert "WORKED EXAMPLES:" not in zero

    assert "WORKED EXAMPLES:" in few

    examples = re.findall(
        r"^Ticket: (.+)\nOutput: (.+)$",
        few,
        flags=re.MULTILINE,
    )

    assert len(examples) == 6

    texts = [text for text, _ in examples]
    labels = [
        parse_category(raw) for _, raw in examples
    ]

    assert len(set(texts)) == 6
    assert set(labels) == set(LABELS)

    evaluation_texts = set(evaluation["text"])

    assert not (set(texts) & evaluation_texts)

    known_pairs = set(
        zip(tickets["text"], tickets["category"])
    )

    assert all(
        (text, label) in known_pairs
        for text, label in zip(texts, labels)
    )

    return list(zip(labels, texts))


def run_contract_checks(zero, few):
    # Valid JSON.
    assert parse_category(
        '{"category":"refund"}'
    ) == "refund"

    invalid_outputs = (
        "not JSON",
        '{"category":"unknown"}',
        '{}',
        '[]',
        '{"category":null}',
        '{"category":123}',
        '{"category":"refund","extra":1}',
        '{"category":"refund","category":"account"}',
        '```json {"category":"refund"} ```',
    )

    for raw in invalid_outputs:
        assert parse_category(raw) is None, raw

    examples = (
        ("My payment was debited", "payment_failure"),
        ("Please refund my payment amount", "payment_failure"),
        ("Please give me my money back", "refund"),
        ("I cannot login", "account"),
        ("An item is missing", "wrong_item"),
        ("The food was spoiled", "food_quality"),
        ("The rider is late", "delivery_delay"),
    )

    for text, expected in examples:
        for prompt in (zero, few):
            assert classify_ticket(text, prompt) == expected
            assert classify_ticket(text, prompt) == expected
            assert text in render_prompt(text, prompt)

    assert classify_ticket(
        "Explain quantum mechanics", zero
    ) is None

    print("JSON validation and classification checks: PASS")


def evaluate(evaluation, prompt):
    actual = evaluation["category"].tolist()

    predictions = [
        classify_ticket(text, prompt)
        for text in evaluation["text"]
    ]

    invalid = sum(p is None for p in predictions)

    correct = sum(
        a == p for a, p in zip(actual, predictions)
    )

    matrix = []
    class_metrics = []
    invalid_by_class = []

    for label in LABELS:
        matrix.append([
            sum(
                a == label and p == predicted
                for a, p in zip(actual, predictions)
            )
            for predicted in LABELS
        ])

        tp = sum(
            a == label and p == label
            for a, p in zip(actual, predictions)
        )

        fp = sum(
            a != label and p == label
            for a, p in zip(actual, predictions)
        )

        fn = sum(
            a == label and p != label
            for a, p in zip(actual, predictions)
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        class_metrics.append(
            (label, precision, recall)
        )

        invalid_by_class.append(
            sum(
                a == label and p is None
                for a, p in zip(actual, predictions)
            )
        )

    assert len(predictions) == 100

    assert sum(map(sum, matrix)) + invalid == 100

    assert sum(
        matrix[i][i] for i in range(len(LABELS))
    ) == correct

    assert sum(invalid_by_class) == invalid

    for i, label in enumerate(LABELS):
        assert (
            sum(matrix[i]) + invalid_by_class[i]
            == actual.count(label)
        )

    return {
        "predictions": predictions,
        "accuracy": correct / len(actual),
        "invalid": invalid,
        "invalid_rate": invalid / len(actual),
        "matrix": matrix,
        "class_metrics": class_metrics,
        "invalid_by_class": invalid_by_class,
    }


def format_results(name, result):
    lines = [
        "### " + name,
        "",
        f"- Accuracy: {result['accuracy']:.4f}",
        f"- Invalid outputs: {result['invalid']}/100",
        f"- Invalid-output rate: {result['invalid_rate']:.4f}",
        "",
        "Per-class precision and recall:",
        "",
        markdown_table(
            ["Category", "Precision", "Recall"],
            [
                [label, f"{precision:.4f}", f"{recall:.4f}"]
                for label, precision, recall
                in result["class_metrics"]
            ],
        ),
        "",
        "Confusion matrix: rows are actual labels; "
        "columns are predicted labels.",
        "",
        markdown_table(
            ["Actual / Predicted", *LABELS],
            [
                [label, *row]
                for label, row
                in zip(LABELS, result["matrix"])
            ],
        ),
        "",
        "Invalid predictions are excluded from the six-by-six "
        "matrix but counted as incorrect in accuracy and "
        "as false negatives for class recall.",
        "",
        markdown_table(
            ["Actual category", "Invalid predictions"],
            zip(LABELS, result["invalid_by_class"]),
        ),
    ]

    return "\n".join(lines)


def update_report(section):
    """Replace only D1 on reruns, preserving later sections."""
    REPORT.parent.mkdir(exist_ok=True)

    block = START + "\n" + section.strip() + "\n" + END

    if REPORT.exists():
        previous = REPORT.read_text(encoding="utf-8")

        if previous.count(START) != 1:
            raise ValueError("Existing report has no unique D1 marker")

        if previous.count(END) != 1:
            raise ValueError("Existing report has no unique D1 end marker")

        first, remainder = previous.split(START, 1)
        _, last = remainder.split(END, 1)

        content = first + block + last
    else:
        content = (
            "# Part D - Support Assistant\n\n"
            + block
            + "\n"
        )

    REPORT.write_text(
        content, encoding="utf-8", newline="\n"
    )


def main():
    tickets = pd.read_csv("data/tickets.csv")

    assert len(tickets) == 600
    assert tickets["ticket_id"].is_unique
    assert tickets[["text", "category"]].notna().all().all()
    assert set(tickets["category"]) == set(LABELS)

    evaluation = tickets.sample(100, random_state=SEED)

    zero = Path(
        "prompts/triage_zero_shot.txt"
    ).read_text(encoding="utf-8")

    few = Path(
        "prompts/triage_few_shot.txt"
    ).read_text(encoding="utf-8")

    examples = validate_prompts(
        zero, few, evaluation, tickets
    )

    print("Evaluation tickets:", len(evaluation))
    print("Few-shot examples:", len(examples))
    print("Example category coverage: 6/6")
    print("Few-shot/evaluation text overlap: 0")

    run_contract_checks(zero, few)

    zero_result = evaluate(evaluation, zero)
    few_result = evaluate(evaluation, few)

    same_predictions = (
        zero_result["predictions"]
        == few_result["predictions"]
    )

    # Both prompts use the same fixed rule-based backend.
    assert same_predictions

    difference = (
        few_result["accuracy"]
        - zero_result["accuracy"]
    )

    section = "\n".join([
        "## D1 - Prompt-engineered ticket triage",
        "",
        "Backend: deterministic keyword-based stub.",
        "",
        "The official language-model fallback is used because "
        "of limited available physical memory. No generative "
        "LLM inference is performed.",
        "",
        "Both prompts contain the required role, task, labels, "
        "constraints and JSON output format.",
        "",
        f"Evaluation: {len(evaluation)} tickets sampled from "
        f"{len(tickets)} tickets with random_state={SEED}.",
        "",
        "Six few-shot examples, one per category, were checked "
        "against the actual evaluation text strings.",
        "",
        "Text overlap: 0.",
        "",
        markdown_table(
            ["Category", "Worked example"],
            examples,
        ),
        "",
        "### Overall comparison",
        "",
        markdown_table(
            ["Prompt", "Accuracy", "Invalid count", "Invalid rate"],
            [
                [
                    "Zero-shot",
                    f"{zero_result['accuracy']:.4f}",
                    zero_result["invalid"],
                    f"{zero_result['invalid_rate']:.4f}",
                ],
                [
                    "Few-shot",
                    f"{few_result['accuracy']:.4f}",
                    few_result["invalid"],
                    f"{few_result['invalid_rate']:.4f}",
                ],
            ],
        ),
        "",
        format_results("Zero-shot results", zero_result),
        "",
        format_results("Few-shot results", few_result),
        "",
        "### Interpretation",
        "",
        f"Both prompts produced identical predictions: "
        f"{same_predictions}. The accuracy difference was "
        f"{difference * 100:.2f} percentage points. "
        "The few-shot examples clarify the desired behavior "
        "and output format, but they do not alter the stub's "
        "fixed keyword rules. This comparison cannot establish "
        "whether few-shot prompting improves a real language "
        "model. The synthetic tickets also use repeated complaint "
        "patterns, so these results do not establish performance "
        "on unfamiliar real-world tickets.",
        "",
    ])

    update_report(section)

    print("\n" + section)

    print("Identical predictions:", same_predictions)
    print("D1 evaluation and metric consistency checks: PASS")
    print("Report saved:", REPORT)


if __name__ == "__main__":
    main()
