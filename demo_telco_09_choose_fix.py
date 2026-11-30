"""Compare a monthly discount and a free second phone line using historical churn."""

import pandas as pd
from threadpoolctl import threadpool_limits

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BILL, CONTROLS, SERVICES, average_churn


DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {0: "non-seniors", 1: "senior citizens"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {"Yes": "customers with dependents", "No": "customers without dependents"},
}
DISCOUNT = 0.10


def report_discount(accounts):
    bills = accounts.groupby(SERVICES)[BILL]
    midpoint = bills.transform("median")
    features = accounts[[*CONTROLS, *SERVICES]].assign(
        BundleMedian=midpoint, BillDifference=accounts[BILL] - midpoint
    )
    model = fit_churn(features, accounts.churn.eq("Yes"))
    cost = DISCOUNT * accounts[BILL]
    discounted = features.assign(BillDifference=features.BillDifference - cost)
    before = model.predict_proba(features)[:, 1]
    after = model.predict_proba(discounted)[:, 1]
    avoided = pd.Series(before - after, index=accounts.index)
    in_range = (accounts[BILL] - cost).ge(bills.transform("min"))

    print("Who should John offer the 10% monthly discount?")
    print("  With a limited budget, we rank groups by estimated departures avoided "
          "per $1,000 in monthly discounts, assuming everyone in the group gets the offer.")
    groups = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            members = accounts[column].eq(value)
            monthly_cost = cost[members].sum()
            benefit = avoided[members].sum()
            groups.append((1000 * benefit / monthly_cost, label, members.sum(),
                           monthly_cost, benefit, in_range[members].mean()))

    for efficiency, label, count, monthly_cost, benefit, coverage in sorted(groups, reverse=True):
        print(f"  {label.capitalize():29} {count:>5,} accounts  "
              f"${monthly_cost:>9,.0f}/mo  {benefit:>+6.1f} departures avoided  "
              f"{efficiency:>+5.2f} per $1,000  {coverage:>4.0%} within past prices")

    efficiency, label, *_ = max(groups)
    if efficiency > 0:
        print(f"  If you test one group first, choose {label} for the highest estimated "
              "retention benefit per dollar.")
    else:
        print("  Hold off on a group-wide rollout. None of the groups shows an "
              "estimated drop in churn from the discount.")
        print(f"  If you must pick one group for a small test, start with {label}. "
              "It ranks highest by this measure.")
    print("  The estimates compare prices for customers with the same services, "
          "accounting for contract, tenure, billing choices and demographics. "
          "Where discounted bills fall below past prices for the same bundle, "
          "the model projects beyond the records.")


def report_free_line(accounts):
    seniors = accounts.loc[accounts.SeniorCitizen.eq(1)]
    eligible = seniors.loc[seniors.phoneService.eq("Yes")
                           & seniors.multipleLines.isin(["Yes", "No"])]
    # The price stays fixed because the offer adds a line at no charge.
    fields = [column for column in [*CONTROLS, *SERVICES, BILL]
              if column not in {"SeniorCitizen", "phoneService"}]
    features = eligible[fields]
    model = fit_churn(features, eligible.churn.eq("Yes"))
    single_line = features.loc[features.multipleLines.eq("No")]
    before = average_churn(model, single_line)
    after = average_churn(model, single_line.assign(multipleLines="Yes"))
    senior_change = (after - before) * len(single_line) / len(seniors)

    print("\nHow would a free second phone line affect senior churn?")
    print(f"  Among {len(single_line):,} seniors with one phone line, estimated churn "
          f"goes from {before:.1%} to {after:.1%} if everyone takes the free line "
          f"({100 * (after - before):+.1f} percentage points).")
    print(f"  Across all {len(seniors):,} seniors, that is {100 * senior_change:+.1f} "
          "percentage points if churn stays the same for everyone else.")
    print("  The comparison holds the monthly bill and other recorded account details "
          "fixed. It uses customers who already chose their line setup.")


def main():
    accounts = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    accounts["Tenure"] = pd.to_numeric(accounts["tenure"], errors="coerce")
    accounts[BILL] = pd.to_numeric(accounts[BILL], errors="coerce")
    accounts = accounts.loc[accounts.churn.isin(["Yes", "No"]),
                            [*CONTROLS, *SERVICES, BILL, "churn"]].dropna()
    with threadpool_limits(limits=1):
        report_discount(accounts)
        report_free_line(accounts)
    print("\nBoth estimates come from historical accounts. A randomized offer test "
          "would measure actual take-up and how much churn each offer prevents.")


if __name__ == "__main__":
    main()
