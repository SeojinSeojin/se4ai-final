"""Estimate how monthly bills and streaming add-ons relate to churn."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import churn_model

SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "streamingTV",
    "streamingMovies",
]


def rate(model, customers, bills, **addons):
    scenario = customers.assign(**{BILL: bills, **addons})
    return 100 * model.predict_proba(scenario)[:, 1].mean()


def difference(after, before):
    gap = after - before
    direction = "higher" if gap >= 0 else "lower"
    return f"{abs(gap):.1f} percentage points {direction}"


def show_monthly_bill(model, features):
    bundles = features.groupby(SERVICES)[BILL]
    prices = bundles.quantile([0.25, 0.75]).unstack()
    prices = prices.loc[bundles.size().ge(10) & prices[0.75].gt(prices[0.25])]
    customers = features.join(prices.rename(columns={0.25: "low", 0.75: "high"}),
                              on=SERVICES, how="inner")
    low, high = customers.pop("low"), customers.pop("high")
    low_rate, high_rate = rate(model, customers, low), rate(model, customers, high)
    print("1. How much does the monthly bill matter for customers on the same services?")
    print(f"   Across {len(customers):,} customers in {len(prices):,} service bundles, "
          f"comparing the 25th- and 75th-percentile bills within each bundle "
          f"showed a gap of ${(high - low).mean():.2f} per month on average.")
    print(f"   Estimated churn was {low_rate:.1f}% at the lower bill and "
          f"{high_rate:.1f}% at the higher bill "
          f"({difference(high_rate, low_rate)} at the higher bill).")


def show_streaming(model, features):
    print("\n2. Do streaming add-ons help customers stay once the higher bill is included?")
    print("   Each comparison keeps the other services the same, including the other "
          "streaming add-on. It uses internet bundles with at least five customers "
          "with and five without the add-on.")
    for addon, label in [("streamingTV", "Streaming TV"), ("streamingMovies", "Streaming movies")]:
        eligible = features.loc[features[addon].isin(["Yes", "No"])]
        other_services = [service for service in SERVICES if service != addon]
        bills = eligible.groupby(other_services + [addon])[BILL]
        counts = bills.size().unstack()
        prices = bills.median().unstack().loc[counts[["No", "Yes"]].ge(5).all(axis=1)]
        customers = eligible.join(prices.rename(columns={"No": "without", "Yes": "with"}),
                                  on=other_services, how="inner")
        without, with_addon = customers.pop("without"), customers.pop("with")
        baseline = rate(model, customers, without, **{addon: "No"})
        same_bill = rate(model, customers, without, **{addon: "Yes"})
        typical_bill = rate(model, customers, with_addon, **{addon: "Yes"})
        print(f"   {label} ({len(customers):,} customers)")
        print(f"   - At the same bill, estimated churn was {same_bill:.1f}% with the "
              f"add-on versus {baseline:.1f}% without it "
              f"({difference(same_bill, baseline)} with the add-on).")
        print(f"   - With the add-on and its typical bill "
              f"(+${(with_addon - without).mean():.2f}/month on average), estimated churn "
              f"was {typical_bill:.1f}%. That's {difference(typical_bill, same_bill)} "
              f"than with the add-on at the same bill, and "
              f"{difference(typical_bill, baseline)} than without the add-on.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    for column in [BILL, "tenure", "SeniorCitizen"]:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers = customers.dropna(subset=[BILL])
    features = customers.drop(columns=["churn", "customerID", "csv_line", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    model = churn_model(features).fit(features, customers["churn"].eq("Yes"))

    show_monthly_bill(model, features)
    show_streaming(model, features)
    print("\nThese comparisons keep the same mix of customers, accounting for tenure, "
          "contract, billing preferences and demographics. Typical bills are the "
          "median observed bills for each bundle and add-on status. The same-bill "
          "streaming scenario is hypothetical. The historical records show "
          "associations. Whether changing prices or adding streaming would change "
          "retention remains untested.")


if __name__ == "__main__":
    main()
