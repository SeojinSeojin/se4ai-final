"""Describe fiber churn and estimate adjusted payment-method differences."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def describe_fiber(customers, churn):
    is_fiber = customers["internetService"].eq("Fiber_optic")
    fiber = customers.loc[is_fiber]
    fiber_churn = churn.loc[is_fiber]
    conditions = {
        "Month-to-month contract": fiber["contract"].eq("Month_to_month"),
        "First year with the company": pd.to_numeric(
            fiber["tenure"], errors="coerce"
        ).le(12),
        "No online security": fiber["onlineSecurity"].eq("No"),
        "No tech support": fiber["techSupport"].eq("No"),
        "Electronic check": fiber["paymentMethod"].eq("Electronic_check"),
        "Paperless billing": fiber["paperlessBilling"].eq("Yes"),
        "No dependents": fiber["dependents"].eq("No"),
    }
    print("1. What do fiber customers who leave have in common?")
    print(f"{fiber_churn.sum():,} of {len(fiber):,} fiber customers left "
          f"({fiber_churn.mean():.1%}).")
    print("Among these customer traits, the following were shared by a majority "
          "of fiber customers who left and were more common among leavers.")
    rows = []
    for label, matches in conditions.items():
        among_leavers = matches[fiber_churn].mean()
        among_stayers = matches[~fiber_churn].mean()
        if among_leavers > 0.5 and among_leavers > among_stayers:
            rows.append((among_leavers - among_stayers, label, among_leavers, among_stayers))
    for _, label, among_leavers, among_stayers in sorted(rows, reverse=True):
        print(f"  {label}: {among_leavers:.0%} of leavers, {among_stayers:.0%} of stayers.")
    print("These traits can overlap. The percentages compare groups in the historical data.")


def compare_payments(customers, churn):
    numeric = [name for name in customers if name[0].isupper()]
    symbolic = [name for name in customers if name not in numeric]
    # Tenure is symbolic under the MOOT header convention.
    features = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median"), SplineTransformer(n_knots=5)
        ), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ], sparse_threshold=1.0)
    observed = features.fit_transform(customers)
    methods = list(PAYMENT_LABELS)
    scenarios = [
        features.transform(customers.assign(paymentMethod=method)) for method in methods
    ]

    def adjusted_rates(sample):
        model = LogisticRegression(solver="liblinear", C=10, max_iter=1000)
        model.fit(observed[sample], churn.iloc[sample])
        return np.array([model.predict_proba(scenario)[:, 1].mean()
                         for scenario in scenarios])

    rng = np.random.default_rng(42)
    n = len(customers)
    rates = adjusted_rates(np.arange(n))
    draws = np.array([adjusted_rates(rng.integers(0, n, n)) for _ in range(300)])
    # Contrast electronic check with each other method in the same bootstrap fit.
    lower, upper = np.percentile(draws[:, :1] - draws[:, 1:], [2.5, 97.5], axis=0)

    print()
    print("2. Is payment method still linked to churn after adjustment?")
    print("The model compares payment methods for the same mix of customers across "
          "all service types, holding the other recorded characteristics fixed.")
    for method, rate in zip(methods, rates):
        print(f"  {PAYMENT_LABELS[method]}: {rate:.1%} estimated churn")
    print("Electronic check compared with each alternative "
          "(difference in percentage points, with a 95% bootstrap interval):")
    for method, rate, lo, hi in zip(methods[1:], rates[1:], lower, upper):
        print(f"  vs. {PAYMENT_LABELS[method]}: {100 * (rates[0] - rate):+.1f} "
              f"({100 * lo:+.1f} to {100 * hi:+.1f})")

    if np.all(lower > 0):
        print("Electronic check was associated with higher churn than all three alternatives "
              "after adjustment.")
    else:
        print("The intervals show which adjusted differences are distinguishable from zero.")
    print("The data are observational. A small randomized pilot offering an easier switch "
          "to automatic payment could test whether the offer actually improves retention.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"])
    data = data.apply(lambda column: column.str.strip().replace("", np.nan))
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    churn = data["churn"].eq("Yes")
    # Charges are observed account characteristics for this churn analysis.
    customers = data.drop(columns=[
        name for name in data if name.endswith("X") or name in {"customerID", "churn"}
    ])
    customers = customers.copy()
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
        else:
            customers[name] = customers[name].fillna("Unknown")
    describe_fiber(customers, churn)
    compare_payments(customers, churn)


if __name__ == "__main__":
    main()
