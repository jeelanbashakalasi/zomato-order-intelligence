"""Training-only analysis for Part A."""

import pandas as pd


def build_training_analysis():
    """Merge training data and calculate A5 statistics."""

    # Load only the imputed training data and reference tables.
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    assert train["order_id"].is_unique
    assert train.isna().sum().sum() == 0
    assert train["cancelled"].isin([0, 1]).all()

    # A5: Restaurant left join.
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )

    # A5: Customer left join.
    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    # Verify both merges.
    assert not merged["_merge_restaurant"].eq("left_only").any()
    assert not merged["_merge_customer"].eq("left_only").any()
    assert len(merged) == len(train)
    assert merged["order_id"].is_unique

    # Verify that all original training values are preserved.
    pd.testing.assert_frame_equal(
        merged[train.columns],
        train.reset_index(drop=True),
    )

    # A5(a): City and weather aggregation.
    city_weather = (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    assert len(city_weather) == 15
    assert city_weather["order_count"].sum() == len(train)
    assert city_weather["cancellation_rate"].between(0, 1).all()

    # A5(b): Percentage of orders taking above 60 minutes.
    delayed = merged.assign(
        is_delayed=merged["delivery_time_min"].gt(60)
    )

    delayed_by_city = (
        delayed.groupby("city")
        .agg(
            total_orders=("order_id", "count"),
            delayed_orders=("is_delayed", "sum"),
            delayed_percentage=("is_delayed", "mean"),
        )
        .reset_index()
    )

    delayed_by_city["delayed_percentage"] *= 100

    # Verify delayed delivery statistics.
    assert len(delayed_by_city) == 5
    assert delayed_by_city["total_orders"].sum() == len(train)
    assert delayed_by_city["delayed_percentage"].between(0, 100).all()

    assert (
        delayed_by_city["delayed_orders"].sum()
        == merged["delivery_time_min"].gt(60).sum()
    )

    return merged, city_weather, delayed_by_city
