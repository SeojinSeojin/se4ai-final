"""Estimate adjusted associations between monthly bills, streaming, and churn."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
PROFILE = [
    "contract", "paymentMethod", "paperlessBilling", "tenure_band",
    "SeniorCitizen", "gender", "partner", "dependents",
]
MIN_GROUP = 10


def fit_churn(frame, categories, numeric=()):
    features = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
        ("numbers", "passthrough", list(numeric)),
    ])
    model = make_pipeline(features, LogisticRegression(max_iter=1000))
    return model.fit(frame, frame["churn"].eq("Yes"))


def churn_percent(model, frame):
    return 100 * model.predict_proba(frame)[:, 1].mean()


def price_report(data):
    data = data.assign(bundle=data[SERVICES + STREAMING].agg("|".join, axis=1))
    bills = data.groupby("bundle")[BILL]
    lower = bills.transform("quantile", q=0.25)
    upper = bills.transform("quantile", q=0.75)
    supported = bills.transform("size").ge(MIN_GROUP) & upper.gt(lower)
    data = data.loc[supported].copy()
    median = data.groupby("bundle")[BILL].transform("median")
    data["bill_difference"] = (data[BILL] - median) / 10
    model = fit_churn(data, ["bundle", *PROFILE], ["bill_difference"])
    low = churn_percent(model, data.assign(bill_difference=(lower[supported] - median) / 10))
    high = churn_percent(model, data.assign(bill_difference=(upper[supported] - median) / 10))
    gap = (upper[supported] - lower[supported]).mean()

    print("1. Monthly bills for the same services")
    print(f"   Across {len(data):,} customers, moving from the lower to the upper")
    print(f"   quartile of bills for the same service bundle (about ${gap:.2f} more")
    print(f"   per month on average) was associated with estimated churn going")
    print(f"   from {low:.2f}% to {high:.2f}% ({high - low:+.2f} percentage points).")


def streaming_report(data):
    eligible = data[STREAMING].isin(["Yes", "No"]).all(axis=1)
    data = data.loc[eligible].copy()
    data["base_bundle"] = data[SERVICES].agg("|".join, axis=1)
    data["streaming"] = data[STREAMING].agg("|".join, axis=1)

    print("\n2. Streaming add-ons and the monthly bill")
    print("   Each row compares customers with the same other services.")
    print("   Negative numbers mean lower estimated churn with streaming.")
    print(f"   {'Add-on':<16} {'Bill gap':>9} {'Churn gap':>12} {'Shared bills':>13} {'Customers':>10}")

    for option, label in [
        ("Yes|No", "TV only"), ("No|Yes", "Movies only"), ("Yes|Yes", "TV and movies"),
    ]:
        pair = data.loc[data["streaming"].isin(["No|No", option])].copy()
        counts = pair.groupby(["base_bundle", "streaming"]).size().unstack(fill_value=0)
        supported = counts.index[counts.ge(MIN_GROUP).all(axis=1)]
        pair = pair.loc[pair["base_bundle"].isin(supported)].copy()
        bills = pair.groupby(["base_bundle", "streaming"])[BILL]
        medians = bills.median().unstack()
        bill_gap = pair["base_bundle"].map(medians[option] - medians["No|No"]).mean()
        overall = fit_churn(pair, ["base_bundle", "streaming", *PROFILE])
        without = pair.assign(streaming="No|No")
        with_addon = pair.assign(streaming=option)
        gap = churn_percent(overall, with_addon) - churn_percent(overall, without)

        # Check how often a customer's bill falls inside the observed range for both options.
        minimum = bills.min().unstack().max(axis=1)
        maximum = bills.max().unstack().min(axis=1)
        overlap = pair[BILL].between(
            pair["base_bundle"].map(minimum), pair["base_bundle"].map(maximum)
        ).mean()
        bill_label = f"${bill_gap:,.2f}"
        print(f"   {label:<16} {bill_label:>9} {gap:>+10.1f} pp "
              f"{overlap:>13.1%} {len(pair):>10,}")


def main():
    data = pd.read_csv(DATA, na_values="?")
    data[BILL] = pd.to_numeric(data[BILL], errors="coerce")
    data = data.loc[data["churn"].isin(["Yes", "No"])].dropna(subset=[BILL]).copy()
    data["tenure_band"] = pd.cut(
        pd.to_numeric(data["tenure"], errors="coerce"),
        bins=[-1, 3, 6, 12, 24, 48, float("inf")],
    ).astype(str)
    categorical = SERVICES + STREAMING + PROFILE
    data[categorical] = data[categorical].fillna("Unknown").astype(str)

    print("Customer churn, monthly bills, and streaming")
    print("Estimates account for contract, time as a customer, billing method,")
    print("and household characteristics. The bill is the monthly total.")
    print()
    price_report(data)
    streaming_report(data)
    print("\nBill gap compares typical monthly bills. Shared bills is the share")
    print("of customers whose bill falls in the range seen for both streaming")
    print("choices within their service bundle.")
    print("Streaming customers paid more and had higher estimated churn in")
    print("these comparisons. With no shared bill range, the records cannot")
    print("tell us how much of that churn gap was due to price. The small")
    print("within-bundle price differences in question 1 cannot answer what")
    print("would happen after a $10 or $20 price increase.")
    print("These are associations from customer records. For a limited")
    print("retention budget, the results give little reason to subsidize")
    print("streaming across the customer base.")


if __name__ == "__main__":
    main()
