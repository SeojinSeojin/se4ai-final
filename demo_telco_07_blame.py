"""Estimate adjusted churn differences for monthly charges and streaming."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
STREAMING = ["streamingTV", "streamingMovies"]
OTHER_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
ACCOUNT = [
    "contract", "paperlessBilling", "paymentMethod", "gender",
    "SeniorCitizen", "partner", "dependents",
]


def load_customers():
    columns = [BILL, "churn", "tenure", *OTHER_SERVICES, *STREAMING, *ACCOUNT]
    customers = pd.read_csv(DATA, usecols=columns, na_values="?")
    # The header marks MonthlyCharges- and SeniorCitizen as numeric.
    for column in (BILL, "SeniorCitizen", "tenure"):
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(subset=[BILL, "tenure", "churn"]).copy()
    customers[OTHER_SERVICES + STREAMING + ACCOUNT] = (
        customers[OTHER_SERVICES + STREAMING + ACCOUNT].astype("string").fillna("Missing")
    )
    customers["base_bundle"] = customers[OTHER_SERVICES].agg("|".join, axis=1)
    customers["streaming"] = customers[STREAMING].agg("|".join, axis=1)
    customers["bundle"] = customers["base_bundle"] + "|" + customers["streaming"]
    bundles = customers.groupby("bundle")[BILL]
    customers["bill_difference"] = customers[BILL] - bundles.transform("mean")
    return customers


def streaming_comparison(customers, choice):
    """Compare bundles that differ only in streaming and have enough observations."""
    internet = customers["internetService"].isin(["DSL", "Fiber_optic"])
    candidates = customers[internet & customers["streaming"].isin(["No|No", choice])]
    bills = candidates.groupby(["base_bundle", "streaming"])[BILL]
    counts = bills.size().unstack()
    common = counts.index[(counts["No|No"] >= 5) & (counts[choice] >= 5)]
    paired = candidates[candidates["base_bundle"].isin(common)]
    means = bills.mean().unstack().loc[common]
    ranges = bills.agg(["min", "max"]).unstack().loc[common]
    overlaps = (
        (ranges["min"]["No|No"] <= ranges["max"][choice])
        & (ranges["min"][choice] <= ranges["max"]["No|No"])
    )
    extra_bill = paired["base_bundle"].map(means[choice] - means["No|No"]).mean()
    low_overlap = (~paired["base_bundle"].map(overlaps)).mean()
    no_streaming = paired.assign(bundle=paired["base_bundle"] + "|No|No", bill_difference=0.0)
    with_streaming = paired.assign(bundle=paired["base_bundle"] + "|" + choice, bill_difference=0.0)
    return no_streaming, with_streaming, extra_bill, low_overlap


def main():
    customers = load_customers()
    y = customers["churn"].eq("Yes").to_numpy()
    features = ColumnTransformer([
        ("categories", OneHotEncoder(), ["bundle", *ACCOUNT]),
        ("tenure", SplineTransformer(n_knots=5), ["tenure"]),
        ("charge", "passthrough", ["bill_difference"]),
    ], sparse_threshold=1.0)
    training = features.fit_transform(customers)

    # Keep the $1 comparison inside the observed bill range for each bundle.
    within = customers.groupby("bundle")["bill_difference"]
    supported = customers[(within.transform("min") <= -0.5) & (within.transform("max") >= 0.5)]
    comparisons = [(
        features.transform(supported.assign(bill_difference=-0.5)),
        features.transform(supported.assign(bill_difference=0.5)),
    )]
    streaming = []
    for label, choice in [("TV only", "Yes|No"), ("Movies only", "No|Yes"), ("Both", "Yes|Yes")]:
        without, with_addons, extra_bill, low_overlap = streaming_comparison(customers, choice)
        comparisons.append((features.transform(without), features.transform(with_addons)))
        streaming.append((label, len(without), extra_bill, low_overlap))

    def estimates(rows):
        model = LogisticRegression(C=10, solver="liblinear").fit(training[rows], y[rows])
        return np.array([
            100 * (model.predict_proba(high)[:, 1] - model.predict_proba(low)[:, 1]).mean()
            for low, high in comparisons
        ])

    effects = estimates(np.arange(len(customers)))
    rng = np.random.default_rng(42)
    samples = [estimates(rng.integers(len(customers), size=len(customers))) for _ in range(200)]
    lower, upper = np.percentile(samples, [2.5, 97.5], axis=0)

    def result(index):
        return (
            f"{effects[index]:+.2f} percentage points "
            f"(95% bootstrap interval {lower[index]:+.2f} to {upper[index]:+.2f})"
        )

    print(f"Customer churn analysis | {len(customers):,} accounts | {y.mean():.1%} churned")
    print()
    print("1. Does paying more for the same services affect churn?")
    print(f"   A $1 higher monthly bill was associated with {result(0)} in churn.")
    print(f"   This compares {len(supported):,} accounts around the typical price of their")
    print("   exact service bundle, adjusting for tenure, contract, billing and demographics.")
    if lower[0] <= 0 <= upper[0]:
        print("   The data show no clear churn difference for a $1 price gap.")
    print()
    print("2. Do streaming add-ons improve retention at the higher bill?")
    print("   Compared with no streaming, at the typical monthly bill for each bundle:")
    for index, (label, count, extra_bill, _) in enumerate(streaming, start=1):
        print(f"   {label}: ${extra_bill:.2f} more per month, {result(index)} in churn ({count:,} accounts).")
    print("   Each comparison uses internet customers with the same other services and")
    print("   adjusts for the same account factors as above.")
    conclusions = []
    for index, (label, *_details) in enumerate(streaming, start=1):
        if lower[index] > 0:
            conclusion = "higher churn"
        elif upper[index] < 0:
            conclusion = "lower churn"
        else:
            conclusion = "no clear difference"
        conclusions.append(f"{label}: {conclusion}")
    print("   " + "; ".join(conclusions) + ".")
    print("   Share of compared accounts in bundles whose bill ranges did not overlap:")
    print("   " + ", ".join(f"{label}: {overlap:.0%}" for label, _, _, overlap in streaming) + ".")
    print("   These comparisons cannot separate the effect of streaming from the")
    print("   effect of its extra cost. These are observational estimates. A small randomized")
    print("   offer test would help decide whether subsidizing streaming is worth the budget.")


if __name__ == "__main__":
    main()
