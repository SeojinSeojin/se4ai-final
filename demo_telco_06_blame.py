"""Describe long-tenure churn and compare billing within demographic groups."""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LONG_TENURE = 36
LONGER_TENURE = 60
PROFILE = {
    "contract": ("Month_to_month", "On a month-to-month contract"),
    "internetService": ("Fiber_optic", "Have fiber internet"),
    "paymentMethod": ("Electronic_check", "Pay by electronic check"),
    "paperlessBilling": ("Yes", "Use paperless billing"),
    "techSupport": ("Yes", "Have tech support"),
    "onlineSecurity": ("Yes", "Have online security"),
}


def load_customers():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Mark the ID as ignored and normalize blank cells before ezr summarizes them.
    header[header.index("customerID")] = "customerIDX"
    rows = (["?" if value == "" else value for value in row] for row in source)
    return ezr.Tbl(chain([header], rows))


def share(table, columns, name, value):
    col = table.cols[columns[name]]
    return f"{col.has.get(value, 0) / col.n:.1%}" if col.n else "unavailable"


def describe_long_tenure(table, columns):
    tenure, churn = columns["tenure"], columns["churn"]
    groups = [[], [], []]
    for row in table.rows:
        if row[tenure] == "?" or row[tenure] < LONG_TENURE:
            continue
        if row[churn] == "Yes":
            groups[0].append(row)
        elif row[churn] == "No":
            groups[1 if row[tenure] >= LONGER_TENURE else 2].append(row)
    leavers, longer, peers = (ezr.clone(table, rows) for rows in groups)

    print("1. What separates customers who leave after several years?")
    print(f"Compare leavers after 3+ years ({len(leavers.rows):,}) with customers")
    print(f"still active after 5+ years ({len(longer.rows):,}). Active customers")
    print(f"at 3 to under 5 years ({len(peers.rows):,}) provide a second reference.")
    print(f"{'Customer characteristic':<34} {'Leavers':>10} {'Active 5+':>10} {'Active 3–<5':>12}")
    for name, (value, label) in PROFILE.items():
        rates = [share(group, columns, name, value) for group in (leavers, longer, peers)]
        print(f"{label:<34} {rates[0]:>10} {rates[1]:>10} {rates[2]:>12}")
    bills = [group.cols[columns["MonthlyCharges-"]] for group in (leavers, longer, peers)]
    amounts = [f"${ezr.mid(col):.2f}" if col.n else "unavailable" for col in bills]
    print(f"{'Average monthly bill':<34} {amounts[0]:>10} {amounts[1]:>10} {amounts[2]:>12}")
    print("Leavers were more often on month-to-month contracts, had fiber more")
    print("often, and paid higher monthly bills than either active group.")
    print("For a low-cost pilot, test a proactive plan review with long-tenured")
    print("customers on month-to-month contracts.")
    print("These are account snapshots. They do not tell us why customers left or")
    print("how long customers who are still active will ultimately stay.")


def churn_rate(rows, churn):
    return sum(row[churn] == "Yes" for row in rows) / len(rows)


def billing_comparison(rows, columns):
    billing = columns["paperlessBilling"]
    churn = columns["churn"]
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    totals = {"Yes": [], "No": []}
    for row in rows:
        if row[billing] not in totals:
            continue
        totals[row[billing]].append(row)
        tenure, contract = row[columns["tenure"]], row[columns["contract"]]
        if tenure != "?" and contract != "?":
            # Compare people at similar stages of their relationship with the provider.
            band = sum(tenure >= cutoff for cutoff in (12, LONG_TENURE, LONGER_TENURE))
            strata[contract, band][row[billing]].append(row)

    for mode, label in (("Yes", "Paperless"), ("No", "Paper bills")):
        customers = totals[mode]
        if customers:
            left = sum(row[churn] == "Yes" for row in customers)
            print(f"  {label}: {left:,}/{len(customers):,} left ({left / len(customers):.1%}).")

    # Give both billing groups the same distribution of contract and tenure,
    # using the combined customer count in each stratum as its weight.
    weighted_gap = covered = 0
    for paperless, paper in ((s["Yes"], s["No"]) for s in strata.values()):
        if paperless and paper:
            weight = len(paperless) + len(paper)
            weighted_gap += weight * (churn_rate(paperless, churn) - churn_rate(paper, churn))
            covered += weight
    if covered:
        gap = weighted_gap / covered
        print(f"  After accounting for contract and tenure: {gap * 100:+.1f} percentage")
        print(f"  points for paperless, across {covered:,} customers with comparable records.")
        return gap
    print("  No comparable contract and tenure groups had both billing types.")
    return None


def describe_billing(table, columns):
    churn = columns["churn"]
    known = [row for row in table.rows if row[churn] in ("Yes", "No")]
    baseline = churn_rate(known, churn)
    groups = defaultdict(list)
    for row in known:
        senior, dependents = row[columns["SeniorCitizen"]], row[columns["dependents"]]
        if senior in (0, 1) and dependents in ("Yes", "No"):
            groups[senior, dependents].append(row)

    print("\n2. Does paperless billing increase churn among higher-risk demographics?")
    print(f"Overall churn was {baseline:.1%}. Higher-risk groups here are combinations")
    print("of senior status and whether customers have dependents with churn above")
    print("that overall rate. Rates show the share who left in this dataset.")
    gaps = []
    for (senior, dependents), rows in sorted(groups.items()):
        rate = churn_rate(rows, churn)
        if rate > baseline:
            age = "Seniors" if senior else "Non-seniors"
            family = "with dependents" if dependents == "Yes" else "without dependents"
            print(f"{age} {family} ({rate:.1%} overall, {len(rows):,} customers)")
            gap = billing_comparison(rows, columns)
            if gap is not None:
                gaps.append(gap)

    if gaps and all(gap > 0 for gap in gaps):
        print("Paperless customers left more often in each higher-risk group even")
        print("after accounting for contract and tenure.")
    elif gaps and any(gap > 0 for gap in gaps):
        print("The relationship varied across groups after accounting for contract and tenure.")
    elif gaps:
        print("Paperless customers did not leave more often after accounting for contract and tenure.")
    print("These records cannot establish whether paperless billing causes churn.")
    print("Use billing preference as a signal for outreach and keep both billing options available.")


def main():
    table = load_customers()
    columns = {name: index for index, name in enumerate(table.names)}
    describe_long_tenure(table, columns)
    describe_billing(table, columns)


if __name__ == "__main__":
    main()
