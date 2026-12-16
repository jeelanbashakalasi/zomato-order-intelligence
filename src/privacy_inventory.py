"""Field-level privacy inventory for the synthetic capstone data."""

import json

from pathlib import Path

import pandas as pd


DIRECT = "Direct identifier"
QUASI = "Quasi-identifier"
NON_IDENTIFYING = "Non-identifying"


# Each entry contains a privacy category and its justification.
PRIVACY_INVENTORY = {

    "orders.csv": {
        "order_id": (
            DIRECT,
            "Unique order record locator, linkable to customer records.",
        ),
        "customer_id": (
            DIRECT,
            "Persistent customer identifier used for record linkage.",
        ),
        "restaurant_id": (
            QUASI,
            "Restaurant reference can help link an order to other records.",
        ),
        "order_ts": (
            QUASI,
            "Precise transaction time can enable record linkage.",
        ),
        "city": (
            QUASI,
            "Geographic information can narrow the matching population.",
        ),
        "items": (
            QUASI,
            "Basket size can help distinguish a transaction.",
        ),
        "order_value_inr": (
            QUASI,
            "Transaction amount can be matched with payment records.",
        ),
        "distance_km": (
            QUASI,
            "Delivery distance can reveal approximate location information.",
        ),
        "prep_time_min": (
            NON_IDENTIFYING,
            "Operational preparation duration, not a personal identifier.",
        ),
        "rider_load": (
            NON_IDENTIFYING,
            "Operational workload count without a rider identifier.",
        ),
        "weather": (
            NON_IDENTIFYING,
            "Environmental condition, not a personal identifier.",
        ),
        "payment_mode": (
            QUASI,
            "Payment preference can contribute to transaction linkage.",
        ),
        "promo_used": (
            QUASI,
            "Customer transaction behaviour can support profiling.",
        ),
        "delivery_time_min": (
            QUASI,
            "Order outcome duration can contribute to record linkage.",
        ),
        "cancelled": (
            QUASI,
            "Customer-linked transaction outcome and behavioural attribute.",
        ),
        "refund_issued": (
            QUASI,
            "Customer-linked refund outcome can support profiling.",
        ),
    },

    "restaurants.csv": {
        "restaurant_id": (
            QUASI,
            "Business identifier can support linkage with customer orders.",
        ),
        "cuisine": (
            NON_IDENTIFYING,
            "Restaurant food category.",
        ),
        "rating": (
            NON_IDENTIFYING,
            "Aggregate restaurant rating.",
        ),
        "avg_prep_min": (
            NON_IDENTIFYING,
            "Aggregate restaurant preparation duration.",
        ),
        "price_tier": (
            NON_IDENTIFYING,
            "Restaurant-level price category.",
        ),
    },

    "customers.csv": {
        "customer_id": (
            DIRECT,
            "Persistent identifier for a customer record.",
        ),
        "city": (
            QUASI,
            "Customer geographic attribute.",
        ),
        "monthly_orders": (
            QUASI,
            "Ordering frequency contributes to behavioural profiling.",
        ),
        "avg_order_value_inr": (
            QUASI,
            "Customer spending pattern can support identification.",
        ),
        "promo_share": (
            QUASI,
            "Customer promotional usage pattern.",
        ),
        "late_night_share": (
            QUASI,
            "Customer time-of-order behavioural pattern.",
        ),
    },

    "interactions.csv": {
        "user_id": (
            DIRECT,
            "Persistent rating-panel user identifier.",
        ),
        "restaurant_id": (
            QUASI,
            "Restaurant interaction can contribute to preference linkage.",
        ),
        "rating": (
            QUASI,
            "Individual rating contributes to a user preference profile.",
        ),
    },

    "tickets.csv": {
        "ticket_id": (
            DIRECT,
            "Unique support record locator, potentially customer-linked.",
        ),
        "text": (
            DIRECT,
            "Free text may contain direct identifiers in real support data.",
        ),
        "category": (
            QUASI,
            "Support issue category can contribute to customer profiling.",
        ),
    },

    "anomaly_truth.csv": {
        "order_id": (
            DIRECT,
            "Unique order reference linking the anomaly to an order.",
        ),
    },

    "help_center.json": {
        "doc_id": (
            NON_IDENTIFYING,
            "Policy document identifier, not a customer identifier.",
        ),
        "text": (
            NON_IDENTIFYING,
            "Curated synthetic policy text rather than customer records.",
        ),
    },

    "golden_set.json": {
        "question": (
            QUASI,
            "Question text can contain contextual details in real usage.",
        ),
        "expected_doc_id": (
            NON_IDENTIFYING,
            "Reference to the expected policy document.",
        ),
    },
}


ALLOWED_CATEGORIES = {
    DIRECT,
    QUASI,
    NON_IDENTIFYING,
}


# The exact prediction-log allow-list established in E4.
ALLOWED_LOG_FIELDS = {
    "timestamp",
    "model_version",
    "endpoint",
    "prediction",
    "confidence",
    "confidence_type",
    "latency_ms",
    "status_code",
    "flag",
}


def collect_json_keys(value, prefix=""):
    """Collect field names, including nested JSON keys."""

    keys = set()

    if isinstance(value, dict):

        for key, item in value.items():

            full_key = (
                f"{prefix}.{key}"
                if prefix
                else key
            )

            keys.add(full_key)

            keys.update(
                collect_json_keys(item, full_key)
            )

    elif isinstance(value, list):

        for item in value:

            keys.update(
                collect_json_keys(item, prefix)
            )

    return keys


def build_privacy_inventory(data_dir="data"):
    """Verify classifications against the actual generated schemas."""

    data_dir = Path(data_dir)

    rows = []

    for filename, classifications in (
        PRIVACY_INVENTORY.items()
    ):

        path = data_dir / filename

        if path.suffix == ".csv":

            columns = pd.read_csv(
                path,
                nrows=0,
            ).columns.tolist()

            actual_fields = set(columns)

        elif path.suffix == ".json":

            content = json.loads(
                path.read_text(encoding="utf-8")
            )

            actual_fields = collect_json_keys(content)

        else:

            raise ValueError(
                f"Unsupported inventory file: {filename}"
            )

        documented_fields = set(classifications)

        missing = actual_fields - documented_fields
        extra = documented_fields - actual_fields

        assert not missing, (
            f"{filename}: Unclassified fields: {missing}"
        )

        assert not extra, (
            f"{filename}: Unknown documented fields: {extra}"
        )

        for field, (category, reason) in (
            classifications.items()
        ):

            assert category in ALLOWED_CATEGORIES

            assert isinstance(reason, str)
            assert reason.strip()

            rows.append({
                "file": filename,
                "field": field,
                "classification": category,
                "reason": reason,
            })

        print(
            f"{filename}: "
            f"{len(actual_fields)} fields covered - PASS"
        )

    table = pd.DataFrame(rows)

    assert not table.duplicated(
        subset=["file", "field"]
    ).any()

    return table


def verify_prediction_log(
    log_path="logs/predictions.jsonl",
):
    """Check available runtime records against the E4 field allow-list."""

    path = Path(log_path)

    if not path.exists():

        print(
            "Runtime log absent; local log inspection skipped."
        )

        return None

    count = 0

    with path.open(
        encoding="utf-8"
    ) as document:

        for number, line in enumerate(
            document,
            start=1,
        ):

            if not line.strip():
                continue

            record = json.loads(line)

            assert isinstance(record, dict)

            assert set(record) == ALLOWED_LOG_FIELDS, (
                f"Unexpected log fields at line {number}"
            )

            count += 1

    assert count > 0

    return count


def main():

    print("=== E6 PRIVACY INVENTORY ===")

    table = build_privacy_inventory()

    csv_entries = table[
        table["file"].str.endswith(".csv")
    ]

    json_entries = table[
        table["file"].str.endswith(".json")
    ]

    assert csv_entries["file"].nunique() == 6
    assert json_entries["file"].nunique() == 2

    assert len(csv_entries) == 34
    assert len(json_entries) == 4
    assert len(table) == 38

    print("\n=== COMPLETE FIELD CLASSIFICATION TABLE ===")

    print(
        "| File | Field | Classification | Reason |"
    )

    print(
        "|---|---|---|---|"
    )

    for row in table.itertuples(index=False):

        print(
            f"| {row.file} "
            f"| {row.field} "
            f"| {row.classification} "
            f"| {row.reason} |"
        )

    print("\n=== PRIVACY INVENTORY SUMMARY ===")

    print("CSV files:", csv_entries["file"].nunique())
    print("JSON files:", json_entries["file"].nunique())
    print("CSV field entries:", len(csv_entries))
    print("JSON field entries:", len(json_entries))
    print("Total classified field entries:", len(table))

    counts = table["classification"].value_counts()

    print("\nClassification counts:")

    for category in [
        DIRECT,
        QUASI,
        NON_IDENTIFYING,
    ]:

        print(
            f"{category}: {int(counts.get(category, 0))}"
        )

    assert int(counts.sum()) == len(table)

    print("\nAll generated data fields classified: PASS")
    print("No duplicate field entries: PASS")
    print("Every classification has a reason: PASS")

    print("\n=== PREDICTION LOG PRIVACY CHECK ===")

    count = verify_prediction_log()

    if count is not None:

        print("Runtime log records checked:", count)
        print("Exact log field allow-list: PASS")
        print("No identifier fields in checked logs: PASS")

    print("\n=== PRIVACY DECISION ===")

    print(
        "Prediction logs must not retain customer, user, "
        "order or ticket identifiers, including "
        "pseudonymised versions."
    )

    print(
        "Monitoring does not require identity linkage."
    )

    print(
        "Field-level checks do not prove complete "
        "anonymisation or absence of all re-identification risks."
    )

    print("\nPrivacy inventory completed successfully.")


if __name__ == "__main__":
    main()