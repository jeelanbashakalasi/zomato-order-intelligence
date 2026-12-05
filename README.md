# Zomato Order Intelligence Platform

## Project Overview

This AI/ML Capstone project develops an end-to-end order
intelligence platform for a fictional food-delivery business
using synthetic data.

The project aims to support delivery-time estimation,
cancellation-risk prediction, customer intelligence,
customer support automation, and responsible model serving.

This is an educational project and does not use real
Zomato customer data or production systems.

## Project Objectives

- Predict estimated delivery time.
- Identify orders with cancellation risk.
- Compare traditional machine learning and neural networks.
- Perform customer segmentation and anomaly detection.
- Build an item-based restaurant recommendation system.
- Develop a retrieval-augmented customer support assistant.
- Serve and monitor the system through a FastAPI application.

## Project Components

| Part | Component | Marks |
|---|---|---:|
| A | Data Foundation and Statistical Audit | 10 |
| B | Predictive Modelling | 42 |
| C | Customer Intelligence | 12 |
| D | Support Assistant | 20 |
| E | MLOps and Responsible AI | 16 |
| Total | | 100 |

## Development Environment

- Operating System: Windows 11
- Python: 3.12.10
- Editor: Visual Studio Code
- Version Control: Git
- Repository Hosting: GitHub
- Virtual Environment: venv
- Computing Approach: CPU-based development

## Repository Structure

```text
zomato-order-intelligence/
    data/
    src/
    scripts/
    reports/
    experiments/
    models/
    prompts/
    app/
    guardrails/
    mlops/
    tests/
    docs/
    README.md
    .gitignore
```

## Dataset and Data Dictionary

All datasets are synthetic and generated using the
unchanged official generator, `data/generate_data.py`,
with random seed 2026. No real Zomato customer data
is used.

### Orders Dataset (`data/orders.csv`)

| Column | Description |
|---|---|
| `order_id` | Order identifier. |
| `customer_id` | Customer identifier used to join customers.csv. |
| `restaurant_id` | Restaurant identifier used to join restaurants.csv. |
| `order_ts` | Order timestamp stored in two formats: YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM. |
| `city` | Order city containing inconsistent case, extra spaces and the spelling Bangalore. |
| `items` | Number of items in the order. |
| `order_value_inr` | Basket value in Indian Rupees; some values are stored as text such as INR 1,240. |
| `distance_km` | Restaurant-to-customer distance in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | Weather condition: clear, rain, heavy_rain or text NA. |
| `payment_mode` | Payment method: upi, card, cod or wallet. |
| `promo_used` | Whether a promotion was used (0 = No, 1 = Yes). |
| `delivery_time_min` | Delivery time in minutes; target variable for Part B Stage 1 (ETA regression). |
| `cancelled` | Cancellation indicator (0 = No, 1 = Yes); target variable for Part B Stage 2. |
| `refund_issued` | Refund indicator (0/1), recorded after the order outcome. |

### Other Generated Datasets

| File | Columns and purpose |
|---|---|
| `restaurants.csv` | restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3). |
| `customers.csv` | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share. Contains three hidden behavioural segments for Part C. |
| `interactions.csv` | user_id, restaurant_id, rating (1 to 5). A separate rating panel; user_id is not the customer_id in customers.csv. |
| `tickets.csv` | ticket_id, text, category. Categories: delivery_delay, refund, wrong_item, payment_failure, food_quality and account. |
| `help_center.json` | 18 policy documents containing doc_id and text. |
| `golden_set.json` | 16 retrieval questions containing question and expected_doc_id. |
| `anomaly_truth.csv` | order_id of 120 orders with injected abnormal baskets (25 to 39 items, INR 14,000 to 40,000). Used only to score anomaly detectors in Part C. |

### Verified Dataset Counts

| Dataset | Records |
|---|---:|
| orders.csv | 12,400 |
| restaurants.csv | 240 |
| customers.csv | 1,800 |
| interactions.csv | 19,694 |
| tickets.csv | 600 |
| anomaly_truth.csv | 120 |
| help_center.json | 18 |
| golden_set.json | 16 |

The raw orders dataset contains 12,000 unique order
identifiers and 400 exact duplicate rows.

The generator reported a cancellation rate of 6.53%
before deliberate data corruption and interaction
matrix sparsity of 91.79%.

All eight generated datasets were successfully read,
and their record counts matched the official reference.

## Reproducibility

The official synthetic data generator uses seed 2026.
Project scripts will use random seed 42 wherever applicable.

Exact dependencies, execution commands, and verified
results will be documented as implementation progresses.

## Project Status

The project is currently under development.

- Repository preparation: Completed.
- Synthetic data generation and verification: Completed.
- Data cleaning and statistical audit: Pending.
- Predictive modelling: Pending.
- Customer intelligence: Pending.
- Support assistant: Pending.
- MLOps and Responsible AI: Pending.
- Final verification: Pending.
