"""Estimate adjusted churn differences for monthly prices and streaming bundles."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges"
SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = [
    "SeniorCitizen", "gender", "partner", "dependents", "contract",
    "paperlessBilling", "paymentMethod",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers.columns = customers.columns.str.rstrip("+-")
    # Tenure is a month count even though the MOOT header starts in lowercase.
    for field in (BILL, "tenure"):
        customers[field] = pd.to_numeric(customers[field], errors="coerce")
    required = SERVICES + STREAMING + [BILL, "tenure", "churn"]
    customers = customers.dropna(subset=required)
    customers = customers[customers.churn.isin(["Yes", "No"])].copy()
    customers[CONTROLS] = customers[CONTROLS].astype("string").fillna("Unknown").astype(str)
    return customers


def fit_churn(customers, numeric, extra_categories=()):
    features = ColumnTransformer([
        ("groups", OneHotEncoder(handle_unknown="ignore"),
         CONTROLS + ["bundle"] + list(extra_categories)),
        ("tenure", SplineTransformer(n_knots=5, degree=2), ["tenure"]),
        ("numeric", StandardScaler(), numeric),
    ])
    model = make_pipeline(features, LogisticRegression(max_iter=2000))
    return model.fit(customers, customers.churn.eq("Yes"))


def churn_rate(model, customers, **changes):
    return model.predict_proba(customers.assign(**changes))[:, 1].mean()


def bill_comparison(customers):
    sample = customers.copy()
    sample["bundle"] = sample.groupby(SERVICES + STREAMING).ngroup()
    bills = sample.groupby("bundle")[BILL]
    sample["lower_bill"] = bills.transform("quantile", q=0.10)
    sample["higher_bill"] = bills.transform("quantile", q=0.90)
    sample["typical_bill"] = bills.transform("median")
    sample = sample[(bills.transform("size") >= 10)
                    & (sample.higher_bill > sample.lower_bill)].copy()
    sample["price_difference"] = sample[BILL] - sample.typical_bill
    model = fit_churn(sample, ["price_difference"])
    low = churn_rate(model, sample, price_difference=sample.lower_bill - sample.typical_bill)
    high = churn_rate(model, sample, price_difference=sample.higher_bill - sample.typical_bill)
    gap = (sample.higher_bill - sample.lower_bill).mean()
    typical = churn_rate(model, sample, price_difference=0)
    one_more = churn_rate(model, sample, price_difference=1)
    print("1. Monthly charges for customers with the same services")
    print(f"   Across {len(sample):,} customers in comparable service bundles, moving from")
    print(f"   a lower to a higher observed bill within each bundle (a ${gap:.2f} average gap)")
    print(f"   was associated with churn going from {low:.1%} to {high:.1%}")
    print(f"   ({100 * (high - low):+.1f} percentage points). At the typical bill,")
    print(f"   an extra $1 was associated with {100 * (one_more - typical):+.2f} points.")


def streaming_comparisons(customers):
    sample = customers[customers.internetService.isin(["DSL", "Fiber_optic"])].copy()
    sample["bundle"] = sample.groupby(SERVICES).ngroup()
    sample["streaming"] = sample.streamingTV + "/" + sample.streamingMovies
    print("\n2. Streaming and retention at the prices customers actually pay")
    for label, option in [("TV only", "Yes/No"), ("Movies only", "No/Yes"),
                          ("TV and movies", "Yes/Yes")]:
        pair = sample[sample.streaming.isin(["No/No", option])]
        counts = pair.groupby(["bundle", "streaming"]).size().unstack(fill_value=0)
        pair = pair[pair.bundle.isin(counts.index[counts.min(axis=1) >= 10])]
        model = fit_churn(pair, [], ["streaming"])
        churn_without = churn_rate(model, pair, streaming="No/No")
        churn_with = churn_rate(model, pair, streaming=option)
        bills = pair.groupby(["bundle", "streaming"])[BILL].median().unstack()
        premium = pair.bundle.map(bills[option] - bills["No/No"]).mean()
        print(f"   {label} vs. no streaming ({len(pair):,} comparable customers)")
        print(f"     Bills were about ${premium:.2f} higher per month. Adjusted churn")
        print(f"     went from {churn_without:.1%} to {churn_with:.1%}"
              f" ({100 * (churn_with - churn_without):+.1f} percentage points).")
    print("   The streaming comparisons include the higher bill. Customers with the")
    print("   same base services rarely pay the same price with and without streaming,")
    print("   so these data cannot reliably separate the value of streaming from its price.")


def main():
    customers = load_customers()
    bill_comparison(customers)
    streaming_comparisons(customers)
    print("\nThe estimates account for tenure, contract, billing, payment, and household")
    print("differences. Customer records show associations. To learn whether a discount")
    print("actually reduces churn, start with a small randomized offer and compare")
    print("retention and discount costs against a group paying the current price.")


if __name__ == "__main__":
    main()
