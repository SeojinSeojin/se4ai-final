"""Compare discount targets and estimate the association with a second line."""

from collections import defaultdict
from math import sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10

# Use single demographic attributes as eligibility rules.
DEMOGRAPHICS = {
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-seniors"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(rows, at):
    # Under equal proportional response, this ranks expected churns avoided per dollar.
    candidates = []
    print("1. Who should get the 10% monthly discount?")
    print(f"   {'Eligible customers':34} {'Count':>6} {'Churn':>8} {'Monthly cost':>14}")
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[at[field]] == value
                     and row[at["MonthlyCharges-"]] != "?"]
            if group:
                outcomes = ezr.adds((row[at["churn"]] for row in group), ezr.Sym())
                churned = outcomes.has.get("Yes", 0)
                cost = DISCOUNT * sum(row[at["MonthlyCharges-"]] for row in group)
                candidates.append((churned / cost, label, cost, churned))
                bill = f"${cost:,.0f}"
                print(f"   {label:34} {len(group):6,} {churned / len(group):8.1%} "
                      f"{bill:>14}")

    _, label, cost, churned = max(candidates)
    print(f"   Start with {label.lower()}. This group gives the most historical")
    print("   churn cases per discount dollar, assuming the same proportional")
    print("   reduction in churn across groups and counting every eligible bill.")
    print(f"   The offer would cost about ${cost:,.0f} per month at current bills.")
    print(f"   If it prevented 1 in 10 churns, about {0.10 * churned:.0f} of this")
    print("   group's historical churn cases would have been avoided.")
    print("   The data contain no discount trial, so that response is illustrative.")
    print("   Randomly hold back some offers within this group to measure the actual lift.")


def estimate_extra_line(rows, at):
    # Standardize to seniors currently on one line using shared strata.
    strata = defaultdict(lambda: {"No": ezr.Sym(), "Yes": ezr.Sym()})
    one_line = 0
    for row in rows:
        lines = row[at["multipleLines"]]
        if (row[at["SeniorCitizen"]] != 1 or row[at["phoneService"]] != "Yes"
                or lines not in {"No", "Yes"}):
            continue
        one_line += lines == "No"
        contract, internet, tenure = (row[at[name]] for name in
                                      ("contract", "internetService", "tenure"))
        if "?" in (contract, internet, tenure):
            continue
        tenure_band = sum(tenure >= boundary for boundary in (12, 24, 48))
        ezr.add(strata[contract, internet, tenure_band][lines], row[at["churn"]])

    weighted_one = weighted_multi = variance = covered = 0
    for counts in strata.values():
        current, multi = counts["No"], counts["Yes"]
        # Small cells give unstable rates and normal-approximation intervals.
        if min(current.n, multi.n) < 10:
            continue
        p = current.has.get("Yes", 0) / current.n
        q = multi.has.get("Yes", 0) / multi.n
        covered += current.n
        weighted_one += current.n * p
        weighted_multi += current.n * q
        variance += current.n**2 * (p * (1 - p) / current.n + q * (1 - q) / multi.n)

    print("\n2. How much would a free additional phone line reduce senior churn?")
    if not covered:
        print("   There are too few comparable seniors to estimate a difference.")
        return
    baseline, comparison = weighted_one / covered, weighted_multi / covered
    change = comparison - baseline
    margin = 1.96 * sqrt(variance) / covered
    print(f"   Among comparable seniors, churn was {baseline:.1%} with one line and")
    print(f"   {comparison:.1%} with multiple lines. That's {change * 100:+.1f} percentage")
    print(f"   points in churn (approximate 95% interval {100 * (change - margin):+.1f}")
    print(f"   to {100 * (change + margin):+.1f} points, for sampling uncertainty only).")
    print(f"   This covers {covered:,} of {one_line:,} seniors with one line, comparing")
    print("   customers with the same contract, internet service and similar tenure.")
    print("   The improvement from a free offer is unknown. Existing multi-line")
    print("   customers chose their plans, and the data do not record a free-line offer.")
    print("   A randomized offer to seniors with one line would measure the effect.")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    at = {name: index for index, name in enumerate(names)}
    names[at["customerID"]] += "X"
    # Treat churn as the outcome even though the source header has no suffix.
    names[at["churn"]] += "!"
    table = ezr.Tbl([names])
    for row in source:
        if row[at["churn"]] in {"Yes", "No"}:
            ezr.addRow(table, row)
    choose_discount(table.rows, at)
    estimate_extra_line(table.rows, at)


if __name__ == "__main__":
    main()
