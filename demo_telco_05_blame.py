"""Describe fiber churn and estimate adjusted payment-method differences."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PAYMENT = {
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}
PROFILE = {
    "contract": {"Month_to_month": "Have a month-to-month contract"},
    "techSupport": {"No": "Have no tech support"},
    "onlineSecurity": {"No": "Have no online security"},
    "onlineBackup": {"No": "Have no online backup"},
    "deviceProtection": {"No": "Have no device protection"},
    "paymentMethod": {"Electronic_check": "Pay by electronic check"},
    "paperlessBilling": {"Yes": "Use paperless billing"},
    "partner": {"No": "Have no partner on record"},
    "dependents": {"No": "Have no dependents on record"},
    "SeniorCitizen": {1: "Are senior citizens"},
    "multipleLines": {"Yes": "Have multiple phone lines"},
    "streamingTV": {"Yes": "Stream TV"},
    "streamingMovies": {"Yes": "Stream movies"},
}


def describe_fiber(data):
    fiber = data.loc[data["internetService"].eq("Fiber_optic")]
    left = fiber.loc[fiber["churn"].eq("Yes")]
    stayed = fiber.loc[fiber["churn"].eq("No")]
    print("1. What do fiber customers who leave tend to have in common?")
    print(f"   {len(left):,} of {len(fiber):,} fiber customers left "
          f"({len(left) / len(fiber):.1%}).")
    comparisons = []
    for column, labels in PROFILE.items():
        for value, label in labels.items():
            left_share = left[column].dropna().eq(value).mean()
            stayed_share = stayed[column].dropna().eq(value).mean()
            if left_share >= 0.5 and left_share > stayed_share:
                comparisons.append((left_share - stayed_share, label, left_share, stayed_share))

    for _, label, left_share, stayed_share in sorted(comparisons, reverse=True)[:5]:
        print(f"   {label}: {left_share:.0%} of those who left vs "
              f"{stayed_share:.0%} of those who stayed.")

    # Interpret tenure as months for this descriptive summary only.
    left_months = pd.to_numeric(left["tenure"], errors="coerce").median()
    stayed_months = pd.to_numeric(stayed["tenure"], errors="coerce").median()
    print(f"   Typical tenure (median): {left_months:g} months for those who left "
          f"vs {stayed_months:g} months for those who stayed.")
    print("   These are separate comparisons within the fiber group.")


def adjusted_payment(data):
    # The identifier is unique to each customer and carries no account attribute.
    features = data.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    numeric = [column for column in features if column[0].isupper()]
    symbolic = [column for column in features if column not in numeric]
    outcome = data["churn"].eq("Yes").to_numpy()
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])

    accounts = preprocessing.fit_transform(features)
    # Keep preprocessing and the population used for comparison fixed across fits.
    scenarios = [
        preprocessing.transform(features.assign(paymentMethod=method)) for method in PAYMENT
    ]

    def estimate(indices):
        model = LogisticRegression(solver="liblinear", max_iter=1000)
        model.fit(accounts[indices], outcome[indices])
        return np.array([model.predict_proba(scenario)[:, 1].mean() for scenario in scenarios])

    rates = estimate(np.arange(len(features)))
    rng = np.random.default_rng(42)
    samples = np.array([
        estimate(rng.integers(len(features), size=len(features))) for _ in range(200)
    ])
    intervals = np.percentile(100 * (samples - samples[:, :1]), [2.5, 97.5], axis=0)
    print("\n2. Does payment method matter after accounting for other recorded details?")
    print("   Estimated churn if the same customer mix used each payment method:")
    for index, (label, rate) in enumerate(zip(PAYMENT.values(), rates)):
        if index == 0:
            print(f"   {label}: {rate:.1%} (comparison baseline)")
            continue
        difference = 100 * (rate - rates[0])
        low, high = intervals[:, index]
        print(f"   {label}: {rate:.1%} ({difference:+.1f} percentage points vs baseline, "
              f"95% bootstrap interval {low:+.1f} to {high:+.1f})")

    higher = [label for label, low in zip(PAYMENT.values(), intervals[0]) if low > 0]
    lower = [label for label, high in zip(PAYMENT.values(), intervals[1]) if high < 0]
    if higher:
        print(f"   {', '.join(higher)} showed higher adjusted churn than automatic bank transfer.")
    if lower:
        print(f"   {', '.join(lower)} showed lower adjusted churn than automatic bank transfer.")
    if not higher and not lower:
        print("   The intervals include zero for every comparison with automatic bank transfer.")
    print("   The analysis covers all customers and adjusts for the other recorded account details.")
    print("   The data cannot establish whether changing how a customer pays would prevent churn.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"])
    for column in data:
        if column[0].isupper() and not column.endswith("X"):
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.loc[data["churn"].isin(["Yes", "No"])]
    describe_fiber(data)
    adjusted_payment(data)


if __name__ == "__main__":
    main()
