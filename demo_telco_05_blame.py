"""Describe fiber churn and estimate adjusted churn rates by payment method."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
REFERENCE = "Bank_transfer_(automatic)"


def describe_fiber(customers, churn):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = churn.loc[fiber.index]
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {left.sum():,} of {len(left):,} fiber customers left ({left.mean():.1%}).")
    print("   Share of fiber customers with each trait, comparing those who left with those who stayed:")

    traits = {
        "Month-to-month contract": fiber["contract"].eq("Month_to_month"),
        "Customer for one year or less": pd.to_numeric(fiber["tenure"]).le(12),
        "No online security": fiber["onlineSecurity"].eq("No"),
        "No tech support": fiber["techSupport"].eq("No"),
        "Paperless billing": fiber["paperlessBilling"].eq("Yes"),
        "Pays by electronic check": fiber[PAYMENT].eq("Electronic_check"),
    }
    for label, trait in traits.items():
        print(f"   {label}: {trait[left].mean():.1%} among leavers vs. {trait[~left].mean():.1%} among stayers.")
    print("   Short tenure and month-to-month contracts give John a starting point for targeting retention outreach.")


def payment_model(numeric, symbolic):
    preprocessing = ColumnTransformer(
        [
            (
                "numbers",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    SplineTransformer(n_knots=4, degree=2, knots="quantile"),
                ),
                numeric,
            ),
            ("categories", OneHotEncoder(handle_unknown="ignore"), symbolic),
        ],
        sparse_threshold=1.0,
    )
    return make_pipeline(preprocessing, LogisticRegression(solver="liblinear"))


def describe_payment(customers, churn, numeric, symbolic):
    methods = [REFERENCE, *sorted(set(customers[PAYMENT].dropna()) - {REFERENCE})]
    model = payment_model(numeric, symbolic).fit(customers, churn)
    preprocessing, classifier = model.steps[0][1], model.steps[1][1]
    observed_features = preprocessing.transform(customers)
    profiles = [
        preprocessing.transform(customers.assign(**{PAYMENT: method}))
        for method in methods
    ]
    rates = np.array([classifier.predict_proba(profile)[:, 1].mean() for profile in profiles])

    # Keep the fitted feature mappings fixed when resampling customer records.
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(200):
        rows = rng.integers(len(customers), size=len(customers))
        classifier.fit(observed_features[rows], churn.iloc[rows])
        sample_rates = np.array([
            classifier.predict_proba(profile[rows])[:, 1].mean() for profile in profiles
        ])
        differences.append(sample_rates - sample_rates[0])
    low, high = np.percentile(differences, [2.5, 97.5], axis=0)

    print("\n2. Does payment method still matter after accounting for other customer details?")
    print("   The model estimates churn for the same mix of customers under each payment method.")
    print("   It accounts for all other recorded customer attributes, excluding the customer ID.")
    print("   Method                         Observed   Adjusted     Adjusted gap vs. bank transfer")
    for i, method in enumerate(methods):
        observed = churn[customers[PAYMENT].eq(method)].mean()
        gap = (
            "reference" if i == 0 else
            f"{100 * (rates[i] - rates[0]):+.1f} pp (95% interval {100 * low[i]:+.1f} to {100 * high[i]:+.1f})"
        )
        print(f"   {method.replace('_', ' ').capitalize():30} {observed:8.1%}   {rates[i]:8.1%}     {gap}")
    electronic = methods.index("Electronic_check")
    if low[electronic] > 0:
        print("   Yes, electronic check is associated with higher churn than automatic bank transfer after adjustment.")
    elif high[electronic] < 0:
        print("   Yes, electronic check is associated with lower churn than automatic bank transfer after adjustment.")
    elif np.any((low[1:] > 0) | (high[1:] < 0)):
        print("   Yes, at least one method differs from automatic bank transfer after adjustment.")
    else:
        print("   The adjusted comparisons with automatic bank transfer are inconclusive.")
    print("   The gaps are in percentage points. The intervals reflect sampling uncertainty.")
    print("   These records cannot tell us whether switching payment methods would reduce churn.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values="?")
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    churn = data["churn"].eq("Yes")
    customers = data.drop(columns=["customerID", "churn"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    numeric = [column for column in customers if column[0].isupper()]
    symbolic = [column for column in customers if column not in numeric]
    for column in numeric:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")

    describe_fiber(customers, churn)
    describe_payment(customers, churn, numeric, symbolic)


if __name__ == "__main__":
    main()
