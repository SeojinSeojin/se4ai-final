"""Estimate how monthly prices and streaming subscriptions relate to churn."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_03_remember import BILL
from demo_telco_05_blame import payment_model


STREAMING = ["streamingTV", "streamingMovies"]
OTHER_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
ACCOUNT = [
    "Tenure", "contract", "paymentMethod", "paperlessBilling", "SeniorCitizen",
    "gender", "partner", "dependents",
]


def churn_rate(model, features):
    return model.predict_proba(features)[:, 1].mean()


def compare_prices(customers):
    services = OTHER_SERVICES + STREAMING
    known = customers.dropna(subset=services).copy()
    bundles = known.groupby(services)
    known["bundle"] = bundles.ngroup().astype(str)
    known["PriceDifference"] = known[BILL] - bundles[BILL].transform("median")
    prices = known.groupby("bundle")["PriceDifference"]
    features = known[ACCOUNT + ["bundle", "PriceDifference"]]
    model = payment_model(features).fit(features, known["left"])

    # Use observed price ranges from bundles with enough accounts to compare.
    eligible = prices.transform("size").ge(20)
    lower, higher = [prices.transform("quantile", q=q) for q in (0.25, 0.75)]
    eligible &= higher.gt(lower)
    comparison = features.loc[eligible]
    low_rate, high_rate = [
        churn_rate(model, comparison.assign(PriceDifference=price.loc[eligible]))
        for price in (lower, higher)
    ]
    gap = 100 * (high_rate - low_rate)
    dollars = (higher - lower).loc[eligible].mean()
    print("1. How much does the monthly bill matter for the same services?")
    print(f"Across {len(comparison):,} accounts in service bundles with at least 20 "
          "customers, we compared the 25th and 75th percentile prices within each bundle.")
    print(f"The higher price averaged ${dollars:.2f} more per month. Estimated churn "
          f"was {low_rate:.1%} at the lower price and {high_rate:.1%} at the higher "
          f"price ({gap:+.2f} percentage points), holding account details fixed.")
    print("Churn varied little across these typical price differences. The comparison "
          "covers small bill differences, so it gives limited insight into larger price changes.")


def compare_streaming(customers):
    internet = customers.loc[
        customers["internetService"].isin(["DSL", "Fiber_optic"])
        & customers[STREAMING].isin(["Yes", "No"]).all(axis=1)
    ].copy()
    internet["streaming"] = internet[STREAMING].eq("Yes").sum(axis=1).astype(str)
    features = internet[ACCOUNT + OTHER_SERVICES + ["streaming", BILL]]
    including_bill = payment_model(features).fit(features, internet["left"])
    without_price = features.drop(columns=BILL)
    overall = payment_model(without_price).fit(without_price, internet["left"])

    print("\n2. Do streaming add-ons help retention once the bill is considered?")
    print(f"Among {len(internet):,} internet customers, we compared the same mix of "
          "accounts and other services under each streaming option.")
    print(f"  {'Streaming':<16} {'Typical bill':>13} {'Estimated churn':>17} "
          f"{'At the same bill':>17}")
    rates = []
    for count, label in [("0", "None"), ("1", "One add-on"), ("2", "Both add-ons")]:
        bill = internet.loc[internet["streaming"].eq(count), BILL].median()
        rate = churn_rate(overall, without_price.assign(streaming=count))
        same_bill = churn_rate(including_bill, features.assign(streaming=count))
        rates.append((rate, same_bill))
        bill_label = f"${bill:.2f}"
        print(f"  {label:<16} {bill_label:>13} {rate:>17.1%} {same_bill:>17.1%}")

    print(f"Compared with no streaming, both add-ons were associated with "
          f"{100 * (rates[2][0] - rates[0][0]):+.1f} percentage points of churn "
          f"overall and {100 * (rates[2][1] - rates[0][1]):+.1f} points at the same "
          "monthly bill. Typical bills are observed medians for each group.")
    print("Streaming customers had higher estimated churn even at the same bill. "
          "The higher bills alone do not explain the pattern in these estimates.")
    print("The same-bill estimates rely on the model where prices for different bundles "
          "have little overlap. These comparisons use account records. They cannot establish whether changing "
          "prices or adding streaming would make customers stay.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].assign(
        left=lambda rows: rows["churn"].eq("Yes"),
        Tenure=lambda rows: pd.to_numeric(rows["tenure"], errors="coerce"),
    ).dropna(subset=[BILL])
    compare_prices(customers)
    compare_streaming(customers)


if __name__ == "__main__":
    main()
