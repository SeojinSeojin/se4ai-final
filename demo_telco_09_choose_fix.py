"""Prioritize a discount pilot and estimate a same-bill phone-line comparison."""

from collections import Counter
from pathlib import Path
from statistics import mean

import ezr
from demo_telco_03_remember import report_rate
from demo_telco_07_blame import BILL, SERVICES, STREAMING, churn_gap, comparisons, estimate


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {"No": "Customers without dependents", "Yes": "Customers with dependents"},
}


def discount(rows):
    print("Who should get the 10% monthly discount?")
    ranked = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[field] == value]
            active = [row for row in group if row["churn"] == "No" and row[BILL] != "?"]
            if not active:
                continue
            rate = sum(row["churn"] == "Yes" for row in group) / len(group)
            cost = 0.10 * mean(row[BILL] for row in active)
            if cost > 0:
                ranked.append((rate / cost, label, rate, cost, len(active)))

    if not ranked:
        print("  No demographic has enough billing and churn data to rank.")
        return

    _, label, rate, cost, count = max(ranked)
    print(f"  Start with {label.lower()}. Their historical churn was {rate:.1%}, "
          f"and the offer would cost an average of ${cost:.2f} per customer per month.")
    print(f"  Covering all {count:,} customers in this group who stayed and have a known "
          f"bill would cost about ${count * cost:,.0f} per month at those bills.")
    print("  This group ranks highest for historical churn per dollar of discount. "
          "That ranking assumes the offer prevents the same fraction of would-be "
          "departures in every group.")
    print("  The records contain no discount results. If the budget is tight, start "
          "with a random subset and compare churn with a group that pays its usual bill.")


def free_line(rows):
    print("\nHow much would a free second phone line reduce senior churn?")
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No")]
    for value, label in (("No", "Seniors with one line"), ("Yes", "Seniors with multiple lines")):
        report_rate(label, Counter(row["churn"] for row in seniors
                                   if row["multipleLines"] == value))

    bundle = tuple(field for field in SERVICES if field != "multipleLines")
    bundle += STREAMING + ("contract",)
    complete = [row for row in seniors
                if all(row[field] != "?" for field in (*bundle, "tenure", BILL))]
    if complete:
        center, controls, churn, bill = comparisons(complete, bundle)
        lines = center([row["multipleLines"] == "Yes" for row in complete])
        if any(lines):
            print("  Comparing seniors with the same other services and contract type, "
                  "and accounting for time as a customer and the monthly bill:")
            churn_gap("Multiple lines versus one at the same bill",
                      estimate(lines, churn, [*controls, bill]))

    print("  The records do not identify anyone offered a free line, so the actual "
          "improvement is unknown. The same-bill comparison gives a benchmark "
          "for the offer.")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    rows = [dict(zip(source.names, row)) for row in source.rows]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]
    discount(known)
    free_line(known)


if __name__ == "__main__":
    main()
