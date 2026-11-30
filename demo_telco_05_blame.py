"""Describe fiber churn and estimate adjusted payment-method differences."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT_METHODS = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Mailed_check": "Mailed check",
    "Electronic_check": "Electronic check",
}


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"], skipinitialspace=True)
    customers = customers.apply(lambda column: column.str.strip()).replace("", np.nan)
    customers = customers.dropna(subset=["churn"])
    customers = customers.drop(columns=[name for name in customers if name.endswith("X")])
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    print("What do fiber customers who leave tend to have in common?")
    print(f"  {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("  Share with each trait among fiber customers who left versus those who stayed")

    # Use interpretable traits that can inform retention outreach.
    traits = [
        ("Month-to-month contract", fiber["contract"].eq("Month_to_month")),
        ("First year as a customer", pd.to_numeric(fiber["tenure"], errors="coerce").le(12)),
        ("No online security", fiber["onlineSecurity"].eq("No")),
        ("No tech support", fiber["techSupport"].eq("No")),
        ("No online backup", fiber["onlineBackup"].eq("No")),
        ("Paperless billing", fiber["paperlessBilling"].eq("Yes")),
        ("Pays by electronic check", fiber["paymentMethod"].eq("Electronic_check")),
    ]
    comparisons = [(name, flag[left].mean(), flag[~left].mean()) for name, flag in traits]
    for name, left_share, stayed_share in sorted(
        comparisons, key=lambda row: row[1] - row[2], reverse=True
    ):
        print(f"  {name:<27} {left_share:6.1%} who left   {stayed_share:6.1%} who stayed")


def compare_payment(customers):
    features = customers.drop(columns=["customerID", "churn"])
    outcome = customers["churn"].eq("Yes").to_numpy()
    numeric = [name for name in features if name[0].isupper()]
    categorical = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), categorical),
        ],
        sparse_threshold=1.0,
    )
    observed = preprocess.fit_transform(features)
    scenarios = [
        preprocess.transform(features.assign(paymentMethod=method))
        for method in PAYMENT_METHODS
    ]

    def adjusted_rates(rows):
        model = LogisticRegression(max_iter=1000, solver="liblinear", random_state=42)
        model.fit(observed[rows], outcome[rows])
        return np.array([model.predict_proba(scenario[rows])[:, 1].mean() for scenario in scenarios])

    rates = adjusted_rates(np.arange(len(features)))
    rng = np.random.default_rng(42)
    draws = np.array([
        adjusted_rates(rng.integers(len(features), size=len(features))) for _ in range(300)
    ])
    intervals = np.percentile(draws[:, 1:] - draws[:, :1], [2.5, 97.5], axis=0)
    print("\nDoes payment method relate to churn after accounting for other customer details?")
    print("  Estimated churn across all customers, comparing payment methods on the")
    print("  same customer profiles. The model holds every recorded customer detail")
    print("  except payment method fixed and leaves out the customer ID.")
    print(f"  {next(iter(PAYMENT_METHODS.values())):<25} {rates[0]:5.1%} (baseline)")
    for i, label in enumerate(list(PAYMENT_METHODS.values())[1:]):
        difference = 100 * (rates[i + 1] - rates[0])
        low, high = 100 * intervals[:, i]
        print(f"  {label:<25} {rates[i + 1]:5.1%} ({difference:+.1f} percentage points vs. baseline,"
              f" 95% interval {low:+.1f} to {high:+.1f})")

    if intervals[0, -1] > 0:
        print("  Electronic-check customers had higher estimated churn than customers using")
        print("  automatic bank transfer, even after accounting for their other recorded details.")
    print("  Whether switching payment methods would reduce churn remains unknown.")


if __name__ == "__main__":
    customers = load_customers()
    describe_fiber(customers)
    compare_payment(customers)
