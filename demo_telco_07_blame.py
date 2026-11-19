"""Estimate how monthly bills and streaming subscriptions relate to churn."""

import pandas as pd

from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import PAYMENT, fit_churn

BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = ["Tenure", "contract", PAYMENT, "paperlessBilling", "SeniorCitizen",
            "gender", "partner", "dependents"]


def mean_risk(model, features, **changes):
    return model.predict_proba(features.assign(**changes))[:, 1].mean()


def print_bills(customers):
    bundles = customers.groupby(BASE_SERVICES + STREAMING).ngroup()
    bills = customers[BILL].groupby(bundles)
    low = bills.transform("quantile", q=0.25)
    high = bills.transform("quantile", q=0.75)
    eligible = bills.transform("size").ge(10) & high.gt(low)
    features = customers.loc[eligible, CONTROLS + [BILL]].assign(
        bundle=bundles[eligible].astype(str)
    )
    model = fit_churn(features, customers.loc[eligible, "churn"].eq("Yes"))
    lower = mean_risk(model, features, **{BILL: low[eligible]})
    higher = mean_risk(model, features, **{BILL: high[eligible]})
    print("How much does the monthly bill matter for customers with the same services?")
    print(f"  Among {len(features):,} customers in service bundles with at least 10 records")
    print("  and a spread in prices, we compared lower- and higher-priced bills")
    print("  (the 25th and 75th percentiles within each bundle).")
    print(f"  The higher bill averaged ${(high - low)[eligible].mean():.2f} more per month.")
    print(f"  Estimated churn went from {lower:.1%} to {higher:.1%} "
          f"({100 * (higher - lower):+.1f} percentage points),")
    print("  accounting for contract, time as a customer, billing and household details.")


def print_streaming(customers):
    internet = customers.loc[customers[STREAMING].isin(["Yes", "No"]).all(axis=1)].copy()
    internet["bundle"] = internet.groupby(BASE_SERVICES).ngroup().astype(str)
    internet["streaming"] = internet[STREAMING].eq("Yes").sum(axis=1).astype(str)
    prices = internet.groupby(["bundle", "streaming"])[BILL].mean().unstack()
    # Compare only bundles where all three subscription counts are represented.
    prices = prices.dropna()
    internet = internet.loc[internet["bundle"].isin(prices.index)]
    features = internet[CONTROLS + ["bundle", "streaming", BILL]]
    left = internet["churn"].eq("Yes")
    with_bill = fit_churn(features, left)
    without_bill = fit_churn(features.drop(columns=BILL), left)
    print("\nDo streaming add-ons help retention, and how does the bill figure in?")
    print(f"  Compared {len(internet):,} internet customers with similar non-streaming services,")
    print("  accounting for contract, time as a customer, billing and household details.")
    print("  Add-ons       Avg. monthly bill   Churn at typical prices   Churn at equal bills")
    rates = {}
    for count, label in [("0", "None"), ("1", "TV or movies"), ("2", "TV and movies")]:
        bill = features["bundle"].map(prices[count]).mean()
        actual = mean_risk(without_bill, features.drop(columns=BILL), streaming=count)
        equal = mean_risk(with_bill, features, streaming=count)
        rates[count] = (actual, equal)
        print(f"  {label:14} ${bill:>8.2f} {actual:>21.1%} {equal:>21.1%}")
    typical_gap, equal_gap = (100 * (both - none)
                              for both, none in zip(rates["2"], rates["0"]))
    print(f"  Taking both add-ons was linked to {typical_gap:+.1f} percentage points of churn")
    print(f"  versus neither at typical prices and {equal_gap:+.1f} points at equal bills.")
    single_gap = 100 * (rates["1"][1] - rates["0"][1])
    print(f"  At equal bills, a single add-on was linked to {single_gap:+.1f} points")
    print("  versus neither. The higher churn with both add-ons persisted at equal bills.")
    print("  The equal-bill estimates may compare prices rarely seen for some bundles.")
    print("  These comparisons show associations. They cannot establish what would happen")
    print("  if we changed prices or added streaming.")


def main():
    customers = pd.read_csv(DATA, na_values="?").rename(columns={"tenure": "Tenure"})
    numeric = ["Tenure", BILL, "SeniorCitizen"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(
        subset=BASE_SERVICES + STREAMING + [BILL]
    )
    symbolic = [column for column in CONTROLS if column[0].islower()]
    customers = customers.fillna(dict.fromkeys(symbolic, "Unknown"))
    print_bills(customers)
    print_streaming(customers)


if __name__ == "__main__":
    main()
