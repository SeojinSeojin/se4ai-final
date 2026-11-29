"""Compare a monthly discount and a free second line using historical churn."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_03_remember import BILL
from demo_telco_05_blame import payment_model
from demo_telco_07_blame import ACCOUNT, OTHER_SERVICES, STREAMING, churn_rate


SERVICES = OTHER_SERVICES + STREAMING
DEMOGRAPHICS = [
    ("SeniorCitizen", 1, "Senior citizens"),
    ("SeniorCitizen", 0, "Non-seniors"),
    ("gender", "Female", "Women"),
    ("gender", "Male", "Men"),
    ("partner", "Yes", "Customers with a partner"),
    ("partner", "No", "Customers without a partner"),
    ("dependents", "Yes", "Customers with dependents"),
    ("dependents", "No", "Customers without dependents"),
]


def choose_discount(customers):
    known = customers.dropna(subset=SERVICES).copy()
    bundles = known.groupby(SERVICES)
    known["bundle"] = bundles.ngroup().astype(str)
    known["PriceDifference"] = known[BILL] - bundles[BILL].transform("median")
    features = known[ACCOUNT + ["bundle", "PriceDifference"]]
    model = payment_model(features).fit(features, known["left"])
    discount = known[BILL] * 0.10
    reduced = known[BILL] - discount
    discounted = features.assign(PriceDifference=features["PriceDifference"] - discount)
    below_range = reduced.lt(bundles[BILL].transform("min"))

    print("1. Who should get the 10% monthly discount?")
    print("With a limited budget, we rank groups by estimated departures prevented "
          "per $1,000 of monthly discounts. Groups can overlap.")
    results = []
    for field, value, label in DEMOGRAPHICS:
        group = known[field].eq(value)
        before = churn_rate(model, features.loc[group])
        after = churn_rate(model, discounted.loc[group])
        retained = (before - after) * group.sum()
        cost = discount.loc[group].sum()
        results.append((1000 * retained / cost, label, group.sum(), cost,
                        retained, below_range.loc[group].mean()))
    results.sort(reverse=True)
    print(f"  {'Customer group':<30} {'Accounts':>8} {'Monthly cost':>13}"
          f" {'Fewer leaving':>14} {'Per $1,000':>11} {'Below price range':>18}")
    for efficiency, label, count, cost, retained, outside in results:
        print(f"  {label:<30} {count:>8,} ${cost:>12,.0f} {retained:>+14.1f}"
              f" {efficiency:>+11.2f} {outside:>18.0%}")

    efficiency, label, *_ = results[0]
    if efficiency > 0:
        print(f"If you test one group first, choose {label.lower()}. It has the "
              "highest estimated retention gain per dollar.")
    else:
        print("The model projects no retention gain for any of these groups. "
              "The records give no basis for a rollout.")
        _, pilot, _, pilot_cost, _, _ = min(results, key=lambda row: row[3])
        print(f"If you need to pick one group to test, start with {pilot.lower()} "
              f"and keep a randomly selected group at the current price. At "
              f"${pilot_cost:,.0f} per month for the whole group, it is the "
              "least expensive group to cover.")
    print("Costs assume every account in the group receives the discount. "
          "The last column shows how often the discounted bill is lower than any "
          "bill we saw for the same services.")


def estimate_free_line(customers):
    seniors = customers.loc[customers["SeniorCitizen"].eq(1)
                            & customers["phoneService"].eq("Yes")
                            & customers["multipleLines"].isin(["Yes", "No"])]
    features = seniors[ACCOUNT + SERVICES + [BILL]]
    model = payment_model(features).fit(features, seniors["left"])
    eligible = features.loc[features["multipleLines"].eq("No")]
    before = churn_rate(model, eligible)
    after = churn_rate(model, eligible.assign(multipleLines="Yes"))
    print("\n2. How much would a free second line change senior churn?")
    print(f"For {len(eligible):,} seniors with one phone line, estimated churn goes "
          f"from {before:.1%} to {after:.1%} if everyone adds a line and keeps the "
          f"same bill. That's a {abs(after - before) * 100:.2f} percentage-point "
          f"{'decrease' if after < before else 'increase'}.")
    other_services = [name for name in SERVICES if name != "multipleLines"]
    observed_bills = features.loc[features["multipleLines"].eq("Yes")].groupby(
        other_services
    )[BILL].agg(["min", "max"])
    ranges = eligible.join(observed_bills, on=other_services)
    supported = ranges[BILL].between(ranges["min"], ranges["max"])
    print(f"Only {supported.mean():.0%} of eligible seniors had bills within the "
          "range paid by senior customers with multiple lines and the same other "
          "services, so the estimate relies heavily on prices we rarely see.")
    print("The estimate compares seniors with one line and multiple lines while "
          "accounting for their bills and other recorded account details. "
          "The effect of making the offer also depends on how many accept it.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].assign(
        left=lambda rows: rows["churn"].eq("Yes"),
        Tenure=lambda rows: pd.to_numeric(rows["tenure"], errors="coerce"),
    ).dropna(subset=[BILL])
    choose_discount(customers)
    estimate_free_line(customers)
    print("\nBoth estimates come from historical bills and services. A randomized "
          "offer test would measure how many departures each offer actually prevents.")


if __name__ == "__main__":
    main()
