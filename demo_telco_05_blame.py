"""Describe fiber churn and estimate the adjusted payment-method association."""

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
    "Bank_transfer_(automatic)": "Automatic bank transfer",
    "Credit_card_(automatic)": "Automatic credit card",
    "Electronic_check": "Electronic check",
    "Mailed_check": "Mailed check",
}


def describe_fiber(customers):
    fiber = customers.loc[customers["internetService"].eq("Fiber_optic")]
    left = fiber.loc[fiber["churn"].eq("Yes")]
    stayed = fiber.loc[fiber["churn"].eq("No")]
    print("1. What do fiber customers who leave have in common?")
    print(f"{len(left):,} of {len(fiber):,} fiber customers left ({len(left) / len(fiber):.1%}).")
    print("Common traits among those who left, compared with fiber customers who stayed:")

    traits = [
        ("contract", "Month_to_month", "On a month-to-month contract"),
        (PAYMENT, "Electronic_check", "Pay by electronic check"),
        ("onlineSecurity", "No", "No online security"),
        ("onlineBackup", "No", "No online backup"),
        ("deviceProtection", "No", "No device protection"),
        ("techSupport", "No", "No tech support"),
        ("paperlessBilling", "Yes", "Use paperless billing"),
        ("partner", "No", "Have no partner"),
        ("dependents", "No", "Have no dependents"),
    ]
    comparisons = []
    for column, value, label in traits:
        left_share = left[column].dropna().eq(value).mean()
        stayed_share = stayed[column].dropna().eq(value).mean()
        if left_share >= 0.5 and left_share > stayed_share:
            comparisons.append((left_share - stayed_share, label, left_share, stayed_share))
    for _, label, left_share, stayed_share in sorted(comparisons, reverse=True)[:5]:
        print(f"  {label}: {left_share:.0%} left group vs {stayed_share:.0%} stayed group")
    left_months = pd.to_numeric(left["tenure"], errors="coerce").median()
    stayed_months = pd.to_numeric(stayed["tenure"], errors="coerce").median()
    print(f"  Typical time as a customer (median): {left_months:g} months vs {stayed_months:g} months")


def compare_payments(customers):
    features = customers.drop(columns=["churn", "customerID"])
    features = features.loc[:, [name for name in features if not name.endswith("X")]]
    target = customers["churn"].eq("Yes").to_numpy()
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    for name in numeric:
        features[name] = pd.to_numeric(features[name], errors="coerce")
    for name in symbolic:
        features[name] = features[name].fillna("(missing)")

    encoder = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), numeric),
            ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
        ],
        sparse_threshold=1.0,
    )
    design = encoder.fit_transform(features)
    methods = list(PAYMENT_LABELS)
    scenarios = [encoder.transform(features.assign(paymentMethod=method)) for method in methods]

    def adjusted_rates(rows):
        model = LogisticRegression(solver="liblinear", max_iter=1000)
        model.fit(design[rows], target[rows])
        return np.array([model.predict_proba(scenario[rows])[:, 1].mean()
                         for scenario in scenarios])

    rates = adjusted_rates(np.arange(len(features)))
    rng = np.random.default_rng(42)
    samples = np.array([
        adjusted_rates(rng.integers(len(features), size=len(features))) for _ in range(300)
    ])
    intervals = np.percentile(samples - samples[:, [0]], [2.5, 97.5], axis=0)

    print("\n2. Does payment method matter after accounting for other customer details?")
    print("Each adjusted rate uses the same customers and changes only the payment method")
    print("in the churn model. The comparison covers all customers, including fiber.")
    print(f"  {'Payment method':<25} {'Observed':>8} {'Adjusted':>8}   "
          "Difference vs automatic bank transfer (95% range)")
    for i, method in enumerate(methods):
        observed = target[features[PAYMENT].eq(method)].mean()
        comparison = "Reference" if i == 0 else (
            f"{100 * (rates[i] - rates[0]):+.1f} points "
            f"({100 * intervals[0, i]:+.1f} to {100 * intervals[1, i]:+.1f})"
        )
        print(f"  {PAYMENT_LABELS[method]:<25} {observed:>8.1%} {rates[i]:>8.1%}   {comparison}")

    electronic = methods.index("Electronic_check")
    if intervals[0, electronic] > 0:
        print("Yes, electronic check use is linked to higher churn than automatic bank")
        print("transfer, even after accounting for the other recorded customer details.")
    else:
        print("The adjusted electronic-check comparison with automatic bank transfer")
        print("is inconclusive.")
    print("The ranges come from resampling customers. These records show associations.")
    print("Whether getting customers to switch payment methods would reduce churn is unknown.")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    describe_fiber(customers)
    compare_payments(customers)


if __name__ == "__main__":
    main()
