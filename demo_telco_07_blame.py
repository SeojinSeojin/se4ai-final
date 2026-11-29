"""Estimate churn associations from the local MOOT telecom data."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
BILL = "MonthlyCharges-"
CONTROLS = [
    "bundle", "tenure_band", "gender", "SeniorCitizen", "partner",
    "dependents", "paperlessBilling", "paymentMethod",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    # These columns have numeric meanings even where their MOOT names are lowercase.
    for column in [BILL, "tenure"]:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(
        subset=BASE_SERVICES + STREAMING + ["contract", BILL, "tenure", "churn"]
    ).copy()
    customers["left"] = customers["churn"].map({"Yes": 1, "No": 0})
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 6, 12, 24, 48, float("inf")]
    ).astype(str)
    return customers


def group_by_bundle(customers, services):
    customers = customers.copy()
    customers["bundle"] = customers.groupby(services + ["contract"]).ngroup().astype(str)
    return customers, customers.groupby("bundle")


def adjusted_rates(customers, variable, low, high):
    """Average model predictions at both settings over the same customers."""
    features = customers[CONTROLS + [variable]].copy()
    features[CONTROLS] = features[CONTROLS].fillna("Missing").astype(str)
    model = make_pipeline(
        ColumnTransformer([
            ("customer", OneHotEncoder(handle_unknown="ignore"), CONTROLS),
            ("comparison", StandardScaler(), [variable]),
        ]),
        LogisticRegression(C=10, max_iter=2000),
    )
    model.fit(features, customers["left"])
    return [
        100 * model.predict_proba(features.assign(**{variable: value}))[:, 1].mean()
        for value in (low, high)
    ]


def price_comparison(customers):
    customers, bundles = group_by_bundle(customers, BASE_SERVICES + STREAMING)
    lower = bundles[BILL].transform("quantile", q=0.25)
    upper = bundles[BILL].transform("quantile", q=0.75)
    middle = bundles[BILL].transform("median")
    eligible = (bundles[BILL].transform("size") >= 5) & (upper > lower)
    customers = customers.loc[eligible].copy()
    customers["bill_difference"] = customers[BILL] - middle.loc[eligible]
    low, high = adjusted_rates(
        customers, "bill_difference",
        (lower - middle).loc[eligible], (upper - middle).loc[eligible],
    )
    gap = (upper - lower).loc[eligible].median()
    print("1. How much does the monthly bill matter for the same services?")
    print(f"   Among {len(customers):,} customers in comparable groups, the gap between")
    print(f"   a lower and higher monthly bill was typically ${gap:.2f}.")
    print(f"   Estimated churn was {low:.1f}% at the lower bill and {high:.1f}% at")
    print(f"   the higher bill ({high - low:+.1f} percentage points).")
    print("   The comparison uses the 25th and 75th percentiles of bills within")
    print("   each exact service package and contract type.")


def streaming_comparison(customers):
    internet = customers[customers["internetService"].ne("No")]
    internet, bundles = group_by_bundle(internet, BASE_SERVICES)
    internet["streams"] = internet[STREAMING].eq("Yes").any(axis=1).astype(int)
    comparable = internet.loc[bundles["streams"].transform("nunique").eq(2)].copy()
    without, with_streaming = adjusted_rates(comparable, "streams", 0, 1)

    bills = comparable.groupby(["bundle", "streams"])[BILL]
    medians = bills.median().unstack()
    counts = comparable.groupby("bundle").size()
    premium = ((medians[1] - medians[0]) * counts).sum() / counts.sum()
    minimums = bills.min().unstack()
    maximums = bills.max().unstack()
    overlap = (minimums.max(axis=1) <= maximums.min(axis=1)).sum()

    print("\n2. Do streaming add-ons improve retention enough to offset the higher bill?")
    print(f"   Among {len(comparable):,} internet customers with comparable packages,")
    print(f"   estimated churn was {without:.1f}% without streaming and {with_streaming:.1f}%")
    print(f"   with TV, movies, or both ({with_streaming - without:+.1f} percentage points).")
    print(f"   Customers with streaming paid about ${premium:.2f} more per month,")
    print("   comparing typical bills for the same other services and contract type.")
    print(f"   Monthly bill ranges overlapped in {overlap} of {len(medians)} comparable")
    print("   groups. The churn comparison includes the extra cost of streaming.")
    print("   In this comparison, streaming customers were more likely to leave.")
    print("   These data cannot separate the effect of streaming from the effect of")
    print("   its price. A small randomized offer would help test whether a subsidy pays off.")


def main():
    customers = load_customers()
    price_comparison(customers)
    streaming_comparison(customers)
    print("\nBoth estimates account for tenure, household and billing characteristics.")
    print("They describe past customers. A price change or offer could have a different effect.")


if __name__ == "__main__":
    main()
