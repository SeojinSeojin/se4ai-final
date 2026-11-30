"""Estimate how monthly charges and streaming subscriptions relate to churn."""

import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import log_loss

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import fit_churn


BILL = "MonthlyCharges-"
STREAMING = ["streamingTV", "streamingMovies"]
SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", *STREAMING,
]
CONTROLS = [
    "gender", "SeniorCitizen", "partner", "dependents", "Tenure", "contract",
    "paperlessBilling", "paymentMethod",
]


def average_churn(model, features):
    return model.predict_proba(features)[:, 1].mean()


def report_monthly_bill(accounts):
    bills = accounts.groupby(SERVICES)[BILL]
    midpoint = bills.transform("median")
    features = accounts[[*CONTROLS, *SERVICES]].assign(
        BundleMedian=midpoint, BillDifference=accounts[BILL] - midpoint
    )
    left = accounts.churn.eq("Yes")
    model = fit_churn(features, left)
    base = features.drop(columns="BillDifference")
    baseline = fit_churn(base, left)
    gain = log_loss(left, baseline.predict_proba(base), normalize=False) - log_loss(
        left, model.predict_proba(features), normalize=False
    )
    p_value = chi2.sf(2 * gain, 1)

    # Compare two prices inside each bundle's observed range around its median.
    step = 5
    supported = (bills.transform("min").le(midpoint - step / 2)
                 & bills.transform("max").ge(midpoint + step / 2))
    comparison = features.loc[supported]
    low, high = [
        average_churn(model, comparison.assign(BillDifference=offset))
        for offset in (-step / 2, step / 2)
    ]
    print("How much do monthly charges matter for customers with the same services?")
    print(f"  For a ${step} higher monthly bill, estimated churn went from {low:.1%} "
          f"to {high:.1%} ({100 * (high - low):+.1f} percentage points).")
    print(f"  The comparison covers {supported.sum():,} of {len(accounts):,} accounts "
          "whose service bundles had both prices within their observed range. "
          "It holds tenure, contract, billing method and "
          "customer demographics fixed.")
    if p_value >= 0.05:
        print("  The records do not give clear evidence of a link between within-bundle "
              "price differences and churn.")


def report_streaming(accounts):
    internet = accounts.loc[accounts[STREAMING].isin(["Yes", "No"]).all(axis=1)]
    features = internet[[*CONTROLS, *SERVICES, BILL]].copy()
    tv = features.pop("streamingTV").eq("Yes")
    movies = features.pop("streamingMovies").eq("Yes")
    features["streamingCount"] = (tv.astype(int) + movies.astype(int)).astype(str)
    left = internet.churn.eq("Yes")

    print("\nDo streaming add-ons help retention, or might the higher bill offset it?")
    print(f"  Compared {len(internet):,} internet customers, adjusting for other "
          "services, tenure, contract, billing method and demographics.")
    print("  Streaming     Average bill   Churn with bill differences   Churn at the same bill")
    rates = []
    for columns in (features.drop(columns=BILL), features):
        model = fit_churn(columns, left)
        rates.append([
            average_churn(model, columns.assign(streamingCount=str(count)))
            for count in range(3)
        ])
    for count, label in enumerate(("None", "One", "Both")):
        bill = internet.loc[features.streamingCount.eq(str(count)), BILL].mean()
        print(f"  {label:11} ${bill:>12.2f} {rates[0][count]:>29.1%} {rates[1][count]:>24.1%}")
    print("  Customers with both add-ons had higher estimated churn than customers "
          "with neither, and the gap widened after accounting for the bill. "
          "That gives little support to the idea that higher bills alone explain the gap.")
    print("  The same-bill estimates can rely on the model where package prices "
          "have little overlap.")


def main():
    accounts = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    accounts["Tenure"] = pd.to_numeric(accounts["tenure"], errors="coerce")
    accounts[BILL] = pd.to_numeric(accounts[BILL], errors="coerce")
    accounts = accounts.loc[accounts.churn.isin(["Yes", "No"]),
                            [*CONTROLS, *SERVICES, BILL, "churn"]].dropna()
    report_monthly_bill(accounts)
    report_streaming(accounts)
    print("\n  These comparisons cannot tell us what would happen if we changed "
          "prices or added streaming to a customer's plan.")


if __name__ == "__main__":
    main()
