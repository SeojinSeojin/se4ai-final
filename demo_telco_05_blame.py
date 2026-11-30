"""Describe fiber churn and estimate adjusted payment-method differences."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = "paymentMethod"
PAYMENT_LABELS = {
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
}


def describe_fiber(data):
    fiber = data.loc[data["internetService"].eq("Fiber_optic")]
    left = fiber["churn"].eq("Yes")
    tenure = pd.to_numeric(fiber["tenure"], errors="coerce")
    short_tenure = tenure.le(12).where(tenure.notna())
    traits = {
        "Month-to-month contract": fiber["contract"].eq("Month_to_month").where(fiber["contract"].notna()),
        "Customer for 12 months or less": short_tenure,
        "No online security": fiber["onlineSecurity"].eq("No").where(fiber["onlineSecurity"].notna()),
        "No tech support": fiber["techSupport"].eq("No").where(fiber["techSupport"].notna()),
        "Pays by electronic check": fiber[PAYMENT].eq("Electronic_check").where(fiber[PAYMENT].notna()),
        "Uses paperless billing": fiber["paperlessBilling"].eq("Yes").where(fiber["paperlessBilling"].notna()),
        "No dependents": fiber["dependents"].eq("No").where(fiber["dependents"].notna()),
    }
    print("1. What do fiber customers who leave have in common?")
    print(f"{left.sum():,} of {len(fiber):,} fiber customers left ({left.mean():.1%}).")
    print("Share with each trait among fiber customers who left and who stayed:")
    differences = []
    for label, trait in traits.items():
        left_rate = trait[left].mean()
        stayed_rate = trait[~left].mean()
        differences.append((left_rate - stayed_rate, label, left_rate, stayed_rate))
    for _, label, left_rate, stayed_rate in sorted(differences, reverse=True):
        print(f"  {label:<34} {left_rate:>6.1%} left group   {stayed_rate:>6.1%} stayed group")
    print("For limited outreach, start by testing a retention offer with newer")
    print("month-to-month fiber customers. These patterns describe who left.")


def adjust_for_payment(data):
    features = data.drop(columns=["churn", "customerID"])
    target = data["churn"].eq("Yes").to_numpy()
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    for name in numeric:
        features[name] = pd.to_numeric(features[name], errors="coerce")

    encoder = ColumnTransformer(
        [
            ("numeric", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
            ), numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), symbolic),
        ],
        sparse_threshold=1.0,
    )
    observed = encoder.fit_transform(features)
    # Score the same customer profiles under each payment method.
    scenarios = [
        encoder.transform(features.assign(**{PAYMENT: method}))
        for method in PAYMENT_LABELS
    ]

    def estimate(rows):
        model = LogisticRegression(solver="liblinear", max_iter=1000)
        model.fit(observed[rows], target[rows])
        return np.array([
            model.predict_proba(scenario[rows])[:, 1].mean()
            for scenario in scenarios
        ])

    adjusted = estimate(np.arange(len(data)))
    rng = np.random.default_rng(42)
    draws = np.array([
        estimate(rng.integers(len(data), size=len(data)))
        for _ in range(300)
    ])
    low, high = np.percentile(100 * (draws - draws[:, :1]), [2.5, 97.5], axis=0)

    print("\n2. Does churn vary by payment method after accounting for other factors?")
    print(f"Adjusted estimates use all {len(data):,} customers, including non-fiber customers.")
    print("The model holds recorded customer, service, contract and billing details fixed.")
    print("Each rate uses the same mix of customers. Differences compare with electronic check.")
    for i, (method, label) in enumerate(PAYMENT_LABELS.items()):
        group = features[PAYMENT].eq(method)
        raw = target[group].mean()
        line = f"  {label:<25} {adjusted[i]:.1%} adjusted ({raw:.1%} observed)"
        if i:
            gap = 100 * (adjusted[i] - adjusted[0])
            line += f", {gap:+.1f} pp (95% interval {low[i]:+.1f} to {high[i]:+.1f})"
        print(line)
    if (high[1:] < 0).any() or (low[1:] > 0).any():
        print("Yes. The model finds an association after adjustment.")
    else:
        print("The adjusted estimates leave the payment differences uncertain.")
    print("pp means percentage points. Intervals come from resampling customers.")
    print("A customer's choice of payment may reflect unmeasured factors, so these")
    print("data cannot tell us whether switching payment methods would reduce churn.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"])
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    data = data.loc[:, ~data.columns.str.endswith("X")]
    describe_fiber(data)
    adjust_for_payment(data)


if __name__ == "__main__":
    main()
