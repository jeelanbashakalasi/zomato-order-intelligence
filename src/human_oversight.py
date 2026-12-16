"""Training-derived human oversight policy for cancellation risk."""

import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.partB_cancel import select_b14_threshold


FN_COST = 120
FP_COST = 15


def build_oversight_policy(sweep, saved_threshold):
    """Derive three risk bands from the training-only cost sweep."""

    required_columns = {
        "Threshold",
        "TN",
        "FP",
        "FN",
        "TP",
        "Total_Cost_INR",
        "Cost_per_1000",
    }

    assert required_columns.issubset(sweep.columns)

    assert len(sweep) == 91

    np.testing.assert_allclose(
        np.sort(sweep["Threshold"].to_numpy()),
        np.arange(5, 96) / 100,
        atol=1e-12,
        rtol=0,
    )

    counts = sweep[["TN", "FP", "FN", "TP"]]

    assert (counts >= 0).all().all()

    totals = counts.sum(axis=1)

    assert totals.nunique() == 1

    total_orders = int(totals.iloc[0])

    assert total_orders == 9568

    positives = sweep["TP"] + sweep["FN"]
    negatives = sweep["TN"] + sweep["FP"]

    assert (positives == 626).all()
    assert (negatives == 8942).all()

    expected_costs = (
        FN_COST * sweep["FN"]
        + FP_COST * sweep["FP"]
    )

    np.testing.assert_allclose(
        sweep["Total_Cost_INR"],
        expected_costs,
        atol=1e-6,
        rtol=0,
    )

    np.testing.assert_allclose(
        sweep["Cost_per_1000"],
        expected_costs / total_orders * 1000,
        atol=1e-6,
        rtol=0,
    )

    # Primary threshold: original minimum-cost decision.
    ranked = sweep.sort_values(
        ["Total_Cost_INR", "Threshold"]
    )

    lower = ranked.iloc[0]

    lower_threshold = float(lower["Threshold"])

    assert lower_threshold == saved_threshold

    # Secondary threshold: cheapest strictly higher threshold.
    higher_candidates = ranked.loc[
        ranked["Threshold"] > lower_threshold
    ]

    assert not higher_candidates.empty

    upper = higher_candidates.iloc[0]

    upper_threshold = float(upper["Threshold"])

    assert upper_threshold > lower_threshold

    # Reproduce the previously observed threshold choices.
    assert np.isclose(lower_threshold, 0.10)
    assert np.isclose(upper_threshold, 0.12)

    print("Training-only threshold selection: PASS")

    # At each threshold, flagged orders equal TP + FP.
    lower_flagged = int(lower["TP"] + lower["FP"])
    upper_flagged = int(upper["TP"] + upper["FP"])

    assert upper_flagged < lower_flagged

    # Actual positive and negative counts in each band.
    rows = [
        {
            "risk_band": "Low",
            "probability_range": (
                f"p <= {lower_threshold:.2f}"
            ),
            "action": "No action",
            "actual_cancelled": int(lower["FN"]),
            "actual_not_cancelled": int(lower["TN"]),
            "proxy_cost_inr": (
                FN_COST * int(lower["FN"])
            ),
        },
        {
            "risk_band": "Medium",
            "probability_range": (
                f"{lower_threshold:.2f} < p "
                f"<= {upper_threshold:.2f}"
            ),
            "action": "Proactive confirmation message",
            "actual_cancelled": int(
                lower["TP"] - upper["TP"]
            ),
            "actual_not_cancelled": int(
                lower["FP"] - upper["FP"]
            ),
            "proxy_cost_inr": (
                FP_COST * int(lower["FP"] - upper["FP"])
            ),
        },
        {
            "risk_band": "High",
            "probability_range": (
                f"p > {upper_threshold:.2f}"
            ),
            "action": "Human support call",
            "actual_cancelled": int(upper["TP"]),
            "actual_not_cancelled": int(upper["FP"]),
            "proxy_cost_inr": (
                FP_COST * int(upper["FP"])
            ),
        },
    ]

    policy = pd.DataFrame(rows)

    policy["orders"] = (
        policy["actual_cancelled"]
        + policy["actual_not_cancelled"]
    )

    policy["orders_per_1000"] = (
        policy["orders"] / total_orders * 1000
    )

    policy["proxy_cost_per_1000_inr"] = (
        policy["proxy_cost_inr"]
        / total_orders * 1000
    )

    assert (policy["actual_cancelled"] >= 0).all()
    assert (policy["actual_not_cancelled"] >= 0).all()

    assert policy["orders"].sum() == total_orders

    assert policy["actual_cancelled"].sum() == 626
    assert policy["actual_not_cancelled"].sum() == 8942

    assert policy["orders"].tolist() == [
        total_orders - lower_flagged,
        lower_flagged - upper_flagged,
        upper_flagged,
    ]

    np.testing.assert_allclose(
        policy["orders_per_1000"].sum(),
        1000,
        atol=1e-9,
        rtol=0,
    )

    assert policy["proxy_cost_inr"].sum() == (
        lower["Total_Cost_INR"]
    )

    np.testing.assert_allclose(
        policy["proxy_cost_per_1000_inr"].sum(),
        lower["Cost_per_1000"],
        atol=1e-6,
        rtol=0,
    )

    summary = {
        "training_orders": total_orders,
        "lower_threshold": lower_threshold,
        "upper_threshold": upper_threshold,
        "lower_binary_cost_per_1000": float(
            lower["Cost_per_1000"]
        ),
        "upper_binary_cost_per_1000": float(
            upper["Cost_per_1000"]
        ),
        "binary_cost_difference_per_1000": float(
            upper["Cost_per_1000"]
            - lower["Cost_per_1000"]
        ),
    }

    return policy, summary


def main():

    print("=== E6 HUMAN OVERSIGHT POLICY ===")

    protected = [
        "data/train.csv",
        "data/test.csv",
        "models/eta_pipeline.joblib",
        "models/cancel_pipeline.joblib",
        "models/cancel_threshold.json",
        "experiments/experiment_log.csv",
        "docs/model_card_eta.md",
        "docs/model_card_cancel_risk.md",
        "docs/decisions.md",
    ]

    def hashes():

        return {
            filename: hashlib.sha256(
                Path(filename).read_bytes()
            ).hexdigest()
            for filename in protected
        }

    before = hashes()

    saved_threshold = float(
        json.loads(
            Path(
                "models/cancel_threshold.json"
            ).read_text(encoding="utf-8")
        )["threshold"]
    )

    assert saved_threshold == 0.10

    # Reproduce the original training OOF cost sweep.
    selected_threshold, sweep = select_b14_threshold()

    assert selected_threshold == saved_threshold

    policy, summary = build_oversight_policy(
        sweep,
        saved_threshold,
    )

    # Compare with previously recorded Stage 2 results.
    assert policy["orders"].tolist() == [
        7819, 388, 1361
    ]

    assert policy["actual_cancelled"].tolist() == [
        275, 46, 305
    ]

    assert policy["actual_not_cancelled"].tolist() == [
        7544, 342, 1056
    ]

    assert policy["proxy_cost_inr"].tolist() == [
        33000, 5130, 15840
    ]

    print("\n=== THRESHOLD SELECTION ===")

    print(json.dumps(summary, indent=2))

    print("\n=== THREE-BAND HUMAN OVERSIGHT TABLE ===")

    print(
        policy.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    print("\n=== COST INTERPRETATION ===")

    print(
        "Low-risk cost: missed cancellations "
        "at INR 120 each."
    )

    print(
        "Medium-risk proxy cost: false-positive "
        "flags at INR 15 each."
    )

    print(
        "High-risk proxy cost: false-positive "
        "flags at INR 15 each."
    )

    print(
        "The total is the original binary classification "
        "cost at threshold 0.10."
    )

    print(
        "Actual message costs, support-call costs and "
        "intervention effectiveness are not specified."
    )

    message_volume = float(
        policy.loc[
            policy["risk_band"] == "Medium",
            "orders_per_1000",
        ].iloc[0]
    )

    call_volume = float(
        policy.loc[
            policy["risk_band"] == "High",
            "orders_per_1000",
        ].iloc[0]
    )

    print(
        "Additional intervention budget per 1000 orders: "
        f"{message_volume:.6f} * message_unit_cost + "
        f"{call_volume:.6f} * call_unit_cost."
    )

    print(
        "Add these costs to the binary proxy only "
        "if they are genuinely incremental and not "
        "already represented by the INR 15 cost."
    )

    print(
        "No actual savings from the three-action "
        "policy are claimed."
    )

    print(
        "No order is automatically cancelled "
        "or denied service."
    )

    print("\n=== OVERSIGHT VERIFICATION ===")

    print("Original Stage 2 sweep reproduced: PASS")
    print("Saved lower threshold retained: PASS")
    print("Upper threshold derived from training sweep: PASS")
    print("Exactly three mutually exclusive bands: PASS")
    print("Training population coverage: PASS")
    print("Positive and negative counts reconciled: PASS")
    print("Expected volumes sum to 1000: PASS")
    print("Original binary cost reconciled: PASS")

    assert before == hashes()

    print("All nine protected files unchanged: PASS")

    print(
        "\nHuman oversight policy verified successfully."
    )


if __name__ == "__main__":
    main()
