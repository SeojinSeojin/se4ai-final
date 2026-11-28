"""Describe fiber churn and estimate adjusted payment-method associations."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def describe_fiber(customers, churn):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = churn.loc[fiber.index]
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("   Share of customers with each trait, among those who left vs. those who stayed:")

    tenure = pd.to_numeric(fiber["tenure"], errors="coerce")
    traits = [
        ("Month-to-month contract", fiber["contract"].eq("Month_to_month"), fiber["contract"]),
        ("Electronic check", fiber[PAYMENT].eq("Electronic_check"), fiber[PAYMENT]),
        ("No tech support plan", fiber["techSupport"].eq("No"), fiber["techSupport"]),
        ("No online security plan", fiber["onlineSecurity"].eq("No"), fiber["onlineSecurity"]),
        ("In their first year", tenure.le(12), tenure),
    ]
    for label, has_trait, values in traits:
        known = values.notna()
        left_share = has_trait.loc[known & left].mean()
        stayed_share = has_trait.loc[known & ~left].mean()
        print(f"   {label}: {left_share:.1%} vs. {stayed_share:.1%}")
    print(f"   Median time as a customer: {tenure[left].median():g} months for those who left")
    print(f"   and {tenure[~left].median():g} months for those who stayed.")


def fit_churn_model(customers, churn):
    numeric = [name for name in customers if name[0].isupper()]
    symbolic = [name for name in customers if name not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ], sparse_threshold=1.0)
    model = make_pipeline(preprocess, LogisticRegression(solver="liblinear"))
    return model.fit(customers, churn)


def adjusted_rates(customers, churn):
    model = fit_churn_model(customers, churn)
    return np.array([
        model.predict_proba(customers.assign(**{PAYMENT: method}))[:, 1].mean()
        for method in PAYMENT_LABELS
    ])


def compare_payments(customers, churn):
    known = customers[PAYMENT].isin(PAYMENT_LABELS)
    customers, churn = customers.loc[known], churn.loc[known]
    estimates = adjusted_rates(customers, churn)

    rng = np.random.default_rng(42)
    draws = []
    for _ in range(200):
        rows = rng.integers(len(customers), size=len(customers))
        draws.append(adjusted_rates(customers.iloc[rows], churn.iloc[rows]))
    draws = np.asarray(draws)

    print("\n2. Is payment method linked to churn after accounting for other variables?")
    print(f"   The model uses {len(customers):,} customers across all service types.")
    print("   It estimates churn for the same customers under each payment method,")
    print("   holding the other recorded customer, service, and billing fields fixed.")
    print("   Payment method                 Observed    Adjusted")
    for method, rate in zip(PAYMENT_LABELS, estimates):
        observed = churn.loc[customers[PAYMENT].eq(method)].mean()
        print(f"   {PAYMENT_LABELS[method]:27} {observed:9.1%} {rate:11.1%}")

    print("   Electronic check compared with each other method, in percentage points:")
    lower_bounds = []
    for col, label in enumerate(list(PAYMENT_LABELS.values())[1:], start=1):
        gap = 100 * (estimates[0] - estimates[col])
        low, high = 100 * np.percentile(draws[:, 0] - draws[:, col], [2.5, 97.5])
        lower_bounds.append(low)
        print(f"   {label}: {gap:+.1f} points (95% bootstrap interval {low:+.1f} to {high:+.1f})")
    if min(lower_bounds) > 0:
        print("   Electronic check is associated with higher churn than each other method.")
    else:
        print("   The intervals show which payment gaps are clear after adjustment.")
    print("   Whether switching a customer's payment method would reduce churn remains unknown.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"], keep_default_na=False)
    data = data.apply(lambda column: column.str.strip()).replace("", np.nan)
    labeled = data["churn"].isin(["Yes", "No"])
    churn = data.loc[labeled, "churn"].eq("Yes")
    # Charges are adjustment variables despite their MOOT minimization suffix.
    predictors = [
        name for name in data if name not in {"customerID", "churn"} and not name.endswith("X")
    ]
    customers = data.loc[labeled, predictors].copy()
    for name in predictors:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")

    describe_fiber(customers, churn)
    compare_payments(customers, churn)


if __name__ == "__main__":
    main()
