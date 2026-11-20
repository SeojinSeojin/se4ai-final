"""Estimate how monthly bills and streaming are associated with telco churn."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
STREAMING = ["streamingTV", "streamingMovies"]
BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
CUSTOMER = [
    "gender", "SeniorCitizen", "partner", "dependents", "paperlessBilling",
    "paymentMethod",
]
GROUP = "service_and_contract"


def load_customers():
    # Tenure is explicitly converted to model elapsed months.
    columns = [*BASE_SERVICES, *STREAMING, *CUSTOMER, "contract", "tenure", PRICE, "churn"]
    types = {name: float if name[0].isupper() else str for name in columns}
    data = pd.read_csv(DATA, usecols=columns, dtype=types, na_values="?")
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce")
    data = data.dropna(subset=[*BASE_SERVICES, *STREAMING, "contract", "tenure", PRICE])
    data = data.loc[data["churn"].isin(["Yes", "No"])].copy()
    data[CUSTOMER] = data[CUSTOMER].astype("string").fillna("Unknown").astype(str)
    data["left"] = data["churn"].eq("Yes").astype(int)
    data["log_tenure"] = np.log1p(data["tenure"])
    data["has_streaming"] = data[STREAMING].eq("Yes").any(axis=1).astype(int)
    return data


def with_groups(data, services):
    return data.assign(
        **{GROUP: data.groupby([*services, "contract"], sort=False).ngroup().astype(str)}
    )


def risk_difference(data, numeric, low, high):
    """Fit adjusted churn rates and average both predictions over the cohort."""
    columns = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), [GROUP, *CUSTOMER]),
        ("numbers", StandardScaler(), ["tenure", "log_tenure", *numeric]),
    ])
    model = make_pipeline(columns, LogisticRegression(C=10, solver="liblinear"))
    model.fit(data, data["left"])
    low_risk = model.predict_proba(data.assign(**low))[:, 1].mean()
    high_risk = model.predict_proba(data.assign(**high))[:, 1].mean()
    return 100 * (high_risk - low_risk)


def describe_change(change):
    direction = "higher" if change >= 0 else "lower"
    return f"{abs(change):.2f} percentage points {direction}"


def price_comparison(data):
    data = with_groups(data, [*BASE_SERVICES, *STREAMING])
    groups = data.groupby(GROUP)[PRICE]
    data = data.assign(
        lower_bill=groups.transform("quantile", q=0.25),
        higher_bill=groups.transform("quantile", q=0.75),
        bill_difference=data[PRICE] - groups.transform("median"),
    )
    data = data.loc[(groups.transform("size") >= 10) & (data.higher_bill > data.lower_bill)]
    median_bill = data[PRICE] - data.bill_difference
    change = risk_difference(
        data, ["bill_difference"], {"bill_difference": data.lower_bill - median_bill},
        {"bill_difference": data.higher_bill - median_bill},
    )
    gap = (data.higher_bill - data.lower_bill).mean()
    print("1. How much does the monthly bill matter for the same services?")
    print(f"   Comparing lower and higher bills within a plan, the bills differed by")
    print(f"   ${gap:.2f}/month on average, and estimated churn was {describe_change(change)}")
    print("   at the higher bill. The comparison uses the 25th and 75th bill percentiles")
    print(f"   for customers with identical")
    print(f"   recorded services and contract terms ({len(data):,} customers).")


def comparable_streaming_groups(data):
    counts = data.groupby([GROUP, "has_streaming"])[PRICE].size().unstack(fill_value=0)
    counts = counts.reindex(columns=[0, 1], fill_value=0)
    return data.loc[data[GROUP].isin(counts.index[(counts >= 5).all(axis=1)])]


def streaming_comparison(data):
    internet = data.loc[data["internetService"].ne("No")]
    data = comparable_streaming_groups(with_groups(internet, BASE_SERVICES))
    off, on = {"has_streaming": 0}, {"has_streaming": 1}
    usual_bill = risk_difference(data, ["has_streaming"], off, on)
    groups = data.groupby([GROUP, "has_streaming"])[PRICE]
    bills = groups.mean().unstack()
    premium = data[GROUP].map(bills[1] - bills[0]).mean()

    # Keep only bill ranges observed for both groups within each base plan.
    lower = groups.min().unstack().max(axis=1)
    upper = groups.max().unstack().min(axis=1)
    overlap = comparable_streaming_groups(data.loc[data[PRICE].between(
        data[GROUP].map(lower), data[GROUP].map(upper)
    )])
    print("\n2. Do streaming add-ons improve retention once the bill is factored in?")
    print(f"   With their usual bills, customers with TV or movie streaming paid")
    print(f"   ${premium:.2f}/month more on average within the same base plan and contract.")
    print(f"   Their estimated churn was {describe_change(usual_bill)} than for")
    print(f"   customers without streaming ({len(data):,} internet customers).")
    if len(overlap):
        same_bill = risk_difference(overlap, [PRICE, "has_streaming"], off, on)
        print(f"   At the same monthly bill, streaming was linked to a {same_bill:+.2f}")
        print(f"   percentage-point change in churn ({len(overlap):,} customers with")
        print("   overlapping bill ranges). The estimates cover different groups,")
        print("   so their gap cannot tell us how much churn the streaming fee causes.")
    else:
        print("   Too few comparable customers paid similar bills to estimate the")
        print("   streaming association at the same price. The data cannot tell us")
        print("   whether the higher bill explains the churn gap.")


def main():
    data = load_customers()
    price_comparison(data)
    streaming_comparison(data)
    print("\nEstimates account for tenure, customer characteristics, and billing setup.")
    print("These historical comparisons cannot establish what a price cut or a new")
    print("streaming offer would do. Lifetime charges also reflect how long the")
    print("customer stayed, so the analysis uses the monthly bill.")


if __name__ == "__main__":
    main()
