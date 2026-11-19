"""Compare churn by monthly bill and streaming subscriptions in the telco data."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
BASE_PACKAGE = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "contract",
]
STREAMING = ["streamingTV", "streamingMovies"]
CUSTOMER = [
    "gender", "SeniorCitizen", "partner", "dependents", "tenure",
    "paperlessBilling", "paymentMethod",
]
MIN_GROUP = 5
BILL_STEP = 1.0


def load_customers():
    # Select the fields explicitly. TotalCharges- includes past months of service.
    fields = BASE_PACKAGE + STREAMING + CUSTOMER + [BILL, "churn"]
    customers = pd.read_csv(DATA, usecols=fields, dtype=str, na_values="?")
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    customers = customers.dropna(subset=BASE_PACKAGE + STREAMING + [BILL, "churn"])
    customers = customers.copy()
    customers[CUSTOMER] = customers[CUSTOMER].fillna("Missing")
    customers["left"] = customers["churn"].map({"Yes": 1, "No": 0})
    customers = customers.dropna(subset=["left"])
    customers["base_package"] = customers.groupby(BASE_PACKAGE).ngroup().astype(str)
    customers["full_package"] = (
        customers.groupby(BASE_PACKAGE + STREAMING).ngroup().astype(str)
    )
    customers["streaming_count"] = customers[STREAMING].eq("Yes").sum(axis=1)
    return customers


def fit_churn(customers, package, numeric):
    encoding = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CUSTOMER + [package]),
        ("numeric", "passthrough", numeric),
    ])
    model = make_pipeline(encoding, LogisticRegression(C=10, max_iter=2000))
    return model.fit(customers, customers["left"])


def price_comparison(customers):
    groups = customers.groupby("full_package")[BILL]
    sample = customers.loc[groups.transform("size") >= MIN_GROUP].copy()
    sample["bill_difference"] = sample[BILL] - groups.transform("mean")
    model = fit_churn(sample, "full_package", ["bill_difference"])

    # Keep both bills inside the observed range of the exact package.
    max_bill = groups.transform("max").loc[sample.index]
    supported = sample.loc[sample[BILL] + BILL_STEP <= max_bill].copy()
    higher = supported.assign(bill_difference=supported["bill_difference"] + BILL_STEP)
    baseline = model.predict_proba(supported)[:, 1].mean()
    raised = model.predict_proba(higher)[:, 1].mean()
    print("1. How much does the monthly bill matter for the same services?")
    print(
        f"   A ${BILL_STEP:.0f} higher monthly bill was associated with "
        f"{100 * raised:.3f}% churn versus {100 * baseline:.3f}% "
        f"({100 * (raised - baseline):+.2f} percentage points)."
    )
    print(
        f"   The model uses {len(sample):,} customers and averages the comparison "
        f"over {len(supported):,} whose package had room for that ${BILL_STEP:.0f} increase."
    )
    print("   It holds the service bundle, contract, tenure, and recorded customer and billing details fixed.")


def streaming_comparison(internet, count):
    sample = internet.loc[internet["streaming_count"].isin([0, count])]
    sizes = sample.groupby(["base_package", "streaming_count"]).size().unstack(fill_value=0)
    eligible = sizes.index[(sizes[[0, count]] >= MIN_GROUP).all(axis=1)]
    sample = sample.loc[sample["base_package"].isin(eligible)].copy()
    sample["has_streaming"] = sample["streaming_count"].eq(count).astype(int)

    # Leave the bill out here so the comparison includes the typical bill difference.
    model = fit_churn(sample, "base_package", ["has_streaming"])
    without = model.predict_proba(sample.assign(has_streaming=0))[:, 1].mean()
    with_streaming = model.predict_proba(sample.assign(has_streaming=1))[:, 1].mean()
    bills = sample.groupby(["base_package", "has_streaming"])[BILL].agg(["mean", "min", "max"])
    with_bill = bills.xs(1, level="has_streaming")
    without_bill = bills.xs(0, level="has_streaming")
    premium = (with_bill["mean"] - without_bill["mean"]).loc[sample["base_package"]].mean()
    overlap = (with_bill["min"] <= without_bill["max"]) & (without_bill["min"] <= with_bill["max"])
    overlap_share = overlap.loc[sample["base_package"]].mean()

    label = "One streaming add-on (TV or movies)" if count == 1 else "Both streaming add-ons"
    print(
        f"   {label} vs. neither ({len(sample):,} customers): "
        f"{100 * with_streaming:.1f}% vs. {100 * without:.1f}% adjusted churn "
        f"({100 * (with_streaming - without):+.1f} percentage points)."
    )
    print(
        f"   The average bill difference within the same underlying packages was "
        f"${premium:+.2f}/month. The two groups' bill ranges overlapped in "
        f"packages covering {overlap_share:.0%} of this comparison group."
    )


def main():
    customers = load_customers()
    price_comparison(customers)
    print("\n2. Do streaming add-ons help retention once customers pay the higher bill?")
    internet = customers.loc[~customers["internetService"].eq("No")]
    for count in (1, 2):
        streaming_comparison(internet, count)
    print("   These comparisons hold the other services, contract, and recorded customer details fixed.")
    print("   The streaming figures reflect the add-ons and their usual bills together.")
    print(
        "\nThese are comparisons of existing customers. They cannot establish what a price "
        "change would do or how much of the streaming difference comes from the bill."
    )


if __name__ == "__main__":
    main()
