"""Residual and segment analysis for the final ETA model."""

import numpy as np
import pandas as pd


def summarize_residuals(frame):
    """Calculate error metrics for one group of orders."""

    residual = frame["residual"].to_numpy(dtype=float)

    assert len(residual) > 0
    assert np.isfinite(residual).all()

    return {
        "orders": len(residual),
        "residual_mean": float(np.mean(residual)),
        "residual_std": float(np.std(residual, ddof=0)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(np.mean(np.abs(residual))),
    }


def analyze_eta_residuals(predictions):
    """Analyze existing predictions without fitting a model."""

    required_columns = [
        "order_id",
        "city",
        "distance_km",
        "actual",
        "predicted",
    ]

    assert set(required_columns).issubset(
        predictions.columns
    )

    # Preserve the original prediction table.
    frame = predictions[required_columns].copy()

    assert len(frame) > 0
    assert frame["order_id"].notna().all()
    assert frame["order_id"].is_unique

    assert np.isfinite(
        frame[["actual", "predicted"]].to_numpy()
    ).all()

    expected_cities = {
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai",
        "Pune",
    }

    assert frame["city"].notna().all()
    assert set(frame["city"]) == expected_cities

    distance = frame["distance_km"]

    assert np.isfinite(distance.dropna()).all()
    assert distance.dropna().gt(0).all()

    # Actual minus predicted.
    frame["residual"] = (
        frame["actual"] - frame["predicted"]
    )

    # 1. Overall residual statistics.
    overall = summarize_residuals(frame)

    # 2. City-level error statistics.
    city_rows = []

    for city, group in frame.groupby(
        "city", sort=True
    ):
        city_rows.append({
            "city": city,
            **summarize_residuals(group),
        })

    city_table = pd.DataFrame(city_rows)

    # 3. Distance-level error statistics.
    # Reuse the fixed B2 feature boundaries.
    bands = pd.cut(
        distance,
        bins=[0, 3, 7, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    )

    # Missing original distances remain separate.
    frame["distance_segment"] = (
        bands.astype(object)
        .where(distance.notna(), "distance missing")
    )

    segment_order = [
        "short",
        "medium",
        "long",
        "distance missing",
    ]

    assert frame["distance_segment"].notna().all()

    distance_rows = []

    for segment in segment_order:
        group = frame.loc[
            frame["distance_segment"] == segment
        ]

        distance_rows.append({
            "distance_segment": segment,
            **summarize_residuals(group),
        })

    distance_table = pd.DataFrame(distance_rows)

    # 4. Verify complete, non-overlapping coverage.
    assert city_table["orders"].sum() == len(frame)

    assert distance_table["orders"].sum() == len(frame)

    missing_count = int(distance.isna().sum())

    assert int(
        distance_table.loc[
            distance_table["distance_segment"]
            == "distance missing",
            "orders",
        ].iloc[0]
    ) == missing_count

    # Verify the RMSE identity:
    # RMSE squared = variance + mean squared.
    np.testing.assert_allclose(
        overall["rmse"] ** 2,
        overall["residual_std"] ** 2
        + overall["residual_mean"] ** 2,
        rtol=0,
        atol=1e-9,
    )

    # Segment-weighted MSE must match overall MSE.
    for table in (city_table, distance_table):
        weighted_mse = float(
            np.average(
                table["rmse"] ** 2,
                weights=table["orders"],
            )
        )

        np.testing.assert_allclose(
            weighted_mse,
            overall["rmse"] ** 2,
            rtol=0,
            atol=1e-9,
        )

    return {
        "overall": overall,
        "city_table": city_table,
        "distance_table": distance_table,
        "missing_distance_count": missing_count,
    }
