"""Describe churn patterns in the supplied telecom customer snapshot."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_rate(customers):
    return mean(row["churn"] == "Yes" for row in customers)


def describe_longtime_customers(customers):
    mid_tenure = [
        row for row in customers
        if row["tenure"] is not None and 36 <= row["tenure"] < 60
    ]
    left = [row for row in mid_tenure if row["churn"] == "Yes"]
    same_tenure = [row for row in mid_tenure if row["churn"] == "No"]
    stayed_longer = [
        row for row in customers
        if row["tenure"] is not None and row["tenure"] >= 60 and row["churn"] == "No"
    ]

    print("1. What separates customers who leave after several years?")
    print(f"{len(left):,} customers left after 3 to under 5 years. Compare them with")
    print(f"{len(stayed_longer):,} still active after 5+ years and "
          f"{len(same_tenure):,} still active after 3 to under 5 years.")
    print()
    print(f"{'Customer characteristic':<43} {'Left 3–<5y':>11} "
          f"{'Active 5+y':>11} {'Active 3–<5y':>13}")
    features = [
        ("Month-to-month contract", "contract", "Month_to_month", False),
        ("Two-year contract", "contract", "Two_year", False),
        ("Fiber internet", "internetService", "Fiber_optic", False),
        ("No tech support (internet customers)", "techSupport", "No", True),
        ("No online security (internet customers)", "onlineSecurity", "No", True),
        ("Pays by electronic check", "paymentMethod", "Electronic_check", False),
    ]
    for label, field, value, internet_only in features:
        shares = []
        for cohort in (left, stayed_longer, same_tenure):
            known = [
                row for row in cohort
                if row[field] is not None
                and (not internet_only or row["internetService"] in {"DSL", "Fiber_optic"})
            ]
            shares.append(f"{mean(row[field] == value for row in known):.1%}" if known else "n/a")
        print(f"{label:<43} {shares[0]:>11} {shares[1]:>11} {shares[2]:>13}")
    print()
    print("Month-to-month contracts and fiber stand out even against customers with")
    print("similar tenure. For a low-cost retention pilot, start with outreach to")
    print("longtime month-to-month fiber customers and ask about service or support.")
    print("This snapshot does not establish why customers left.")


def comparable_billing_rates(customers):
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in customers:
        if row["tenure"] is None:
            continue
        key = (
            row["tenure"] // 12, row["contract"], row["internetService"],
            row["paymentMethod"],
        )
        if None not in key:
            strata[key][row["paperlessBilling"]].append(row)

    weight_total = paperless_total = paper_total = covered = 0
    for billing_groups in strata.values():
        paperless, paper = billing_groups["Yes"], billing_groups["No"]
        if paperless and paper:
            size = len(paperless) + len(paper)
            # Give greatest weight to strata with many customers in both groups.
            weight = len(paperless) * len(paper) / size
            weight_total += weight
            paperless_total += weight * churn_rate(paperless)
            paper_total += weight * churn_rate(paper)
            covered += size
    if weight_total:
        return paperless_total / weight_total, paper_total / weight_total, covered
    return None


def describe_billing(customers):
    groups = defaultdict(list)
    for row in customers:
        key = row["SeniorCitizen"], row["partner"], row["dependents"]
        if None not in key:
            groups[key].append(row)

    overall = churn_rate(customers)
    print("\n2. Does paperless billing increase churn risk in high-risk groups?")
    print(f"Overall churn was {overall:.1%}. A high-risk group here has at least 100")
    print("customers and above-average churn across billing types. Groups are defined")
    print("by senior status, partner status, and whether customers have dependents.")
    print()
    for (senior, partner, dependents), group in sorted(
        groups.items(), key=lambda item: churn_rate(item[1]), reverse=True
    ):
        rate = churn_rate(group)
        if len(group) < 100 or rate <= overall:
            continue
        age = "Seniors" if senior == "1" else "Non-seniors"
        partner_label = "with a partner" if partner == "Yes" else "without a partner"
        dependent_label = "with dependents" if dependents == "Yes" else "without dependents"
        print(f"{age} {partner_label}, {dependent_label} ({rate:.1%} overall)")
        known = [row for row in group if row["paperlessBilling"] in {"Yes", "No"}]
        for value, label in (("Yes", "Paperless"), ("No", "Paper")):
            cohort = [row for row in known if row["paperlessBilling"] == value]
            if cohort:
                left = sum(row["churn"] == "Yes" for row in cohort)
                print(f"  {label}: {left / len(cohort):.1%} churn ({left}/{len(cohort):,})")
        adjusted = comparable_billing_rates(known)
        if adjusted:
            paperless, paper, covered = adjusted
            gap = (paperless - paper) * 100
            print(f"  Like-for-like: {paperless:.1%} paperless vs {paper:.1%} paper "
                  f"({gap:+.1f} percentage points, {covered:,}/{len(known):,} comparable)")
        else:
            print("  No comparable groups with both billing types.")
    print()
    print("Like-for-like rates compare customers with the same contract, internet")
    print("service, payment method, and tenure band (12-month intervals). The rates")
    print("give more weight to groups with many customers on both billing types.")
    print("The raw rates are higher for paperless customers in these groups, but")
    print("the gaps shrink after comparison. These records cannot establish that")
    print("paperless billing causes churn or that switching customers to paper would help.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = []
        for raw in csv.DictReader(source):
            row = {
                field: value.strip() if value and value.strip() not in {"", "?"} else None
                for field, value in raw.items()
            }
            if row["churn"] in {"Yes", "No"}:
                # The source labels tenure as symbolic, but its values are month counts.
                row["tenure"] = int(row["tenure"]) if row["tenure"] is not None else None
                customers.append(row)

    describe_longtime_customers(customers)
    describe_billing(customers)


if __name__ == "__main__":
    main()
