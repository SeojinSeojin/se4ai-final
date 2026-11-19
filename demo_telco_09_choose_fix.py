"""Compare two proposed retention offers using the Telco churn snapshot."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
SCENARIO_LIFT = 0.10  # Assumed relative reduction in churn, independent of price cut.
MIN_PER_GROUP = 5


def choose_discount(rows, columns):
    demographics = {
        "gender": {"Female": "Women", "Male": "Men"},
        "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
        "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
        "dependents": {
            "Yes": "Customers with dependents",
            "No": "Customers without dependents",
        },
    }
    options = []
    for field, labels in demographics.items():
        for value, label in labels.items():
            group = [
                row for row in rows
                if row[columns[field]] == value and row[columns["MonthlyCharges-"]] != "?"
            ]
            if not group:
                continue
            churned = sum(row[columns["churn"]] == "Yes" for row in group)
            cost = DISCOUNT * sum(row[columns["MonthlyCharges-"]] for row in group)
            if cost > 0:
                options.append((SCENARIO_LIFT * churned / cost, label, len(group), churned, cost))

    print("1. Who should get the 10% monthly discount?")
    print("   For a limited budget, compare churn prevented per dollar of discounts.")
    print("   This scenario assumes the offer cuts churn by 10% relative in every group.")
    print("   The records contain no offer results to measure that response.")
    print("   Each option uses one demographic characteristic. Groups can overlap.")
    print()
    print(f"   {'Offer to':<30} {'Customers':>9} {'Churn':>7} {'Monthly cost':>14} {'Per $1k':>9}")
    for score, label, count, churned, cost in sorted(options, reverse=True):
        monthly_cost = f"${cost:,.0f}"
        print(f"   {label:<30} {count:>9,} {churned / count:>7.1%} "
              f"{monthly_cost:>14} {score * 1000:>9.2f}")
    _, label, count, churned, cost = max(options)
    print()
    print(f"   Prioritize {label.lower()}. Offering the discount to all {count:,} would")
    print(f"   cost about ${cost:,.0f} per month at current bills and could prevent about")
    print(f"   {churned * SCENARIO_LIFT:,.0f} departures over the same period covered by the churn data.")
    print("   The last column shows those scenario departures prevented per $1,000")
    print("   of monthly discount cost. The data do not establish a monthly churn effect.")
    print("   Seniors are close on this measure and cost less to cover as a whole.")


def compare_senior_lines(rows, columns):
    strata = defaultdict(lambda: {"No": ezr.Num(), "Yes": ezr.Num()})
    eligible = ezr.Num()
    existing = ezr.Num()
    for row in rows:
        if row[columns["SeniorCitizen"]] != 1 or row[columns["phoneService"]] != "Yes":
            continue
        lines = row[columns["multipleLines"]]
        if lines not in ("No", "Yes"):
            continue
        churned = int(row[columns["churn"]] == "Yes")
        ezr.add(eligible if lines == "No" else existing, churned)
        tenure = row[columns["tenure"]]
        contract = row[columns["contract"]]
        internet = row[columns["internetService"]]
        if "?" in (tenure, contract, internet):
            continue
        tenure_band = sum(int(tenure) >= cutoff for cutoff in (6, 12, 24, 48))
        ezr.add(strata[contract, internet, tenure_band][lines], churned)

    matched = [
        (groups["No"], groups["Yes"]) for groups in strata.values()
        if min(groups["No"].n, groups["Yes"].n) >= MIN_PER_GROUP
    ]
    covered = sum(one.n for one, _ in matched)
    print("\n2. Would a free extra phone line reduce churn among seniors?")
    print("   The records cannot establish how much a free line would change churn.")
    if eligible.n and existing.n:
        print(f"   Observed churn was {eligible.mu:.1%} among {eligible.n:,} seniors with one")
        print(f"   line and {existing.mu:.1%} among {existing.n:,} seniors with multiple lines.")
    if not covered:
        print("   There were too few comparable seniors for an adjusted estimate.")
        return
    baseline = sum(one.n * one.mu for one, _ in matched) / covered
    comparison = sum(one.n * many.mu for one, many in matched) / covered
    difference = 100 * (comparison - baseline)
    print("   Comparing seniors with similar tenure, contract and internet service,")
    print(f"   churn was {baseline:.2%} with one line versus an adjusted {comparison:.2%}")
    print(f"   with multiple lines ({difference:+.1f} percentage points for multiple lines).")
    print(f"   This comparison covers {covered:,} of {eligible.n:,} eligible seniors and uses")
    print(f"   groups with at least {MIN_PER_GROUP} seniors on each side. It compares existing plans.")
    print("   A randomized pilot among seniors with one line would measure the offer's effect.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {name: at for at, name in enumerate(table.names) if not name.endswith("X")}
    rows = [row for row in table.rows if row[columns["churn"]] in ("Yes", "No")]
    choose_discount(rows, columns)
    compare_senior_lines(rows, columns)


if __name__ == "__main__":
    main()
