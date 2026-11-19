"""Compare long-tenure customers and paperless billing churn in high-risk groups."""

from collections import defaultdict
from statistics import median

import ezr
from demo_telco_03_remember import churn_rate, describe
from demo_telco_04_remember_guess import BILL, DATA


def describe_tenure(customers):
    known = [row for row in customers if row["tenure"] != "?"]
    left = [row for row in known if row["churn"] == "Yes" and 36 <= row["tenure"] < 60]
    stayed = [row for row in known if row["churn"] == "No" and row["tenure"] >= 60]
    print("1. What separates customers who leave after several years from longer-staying customers?")
    print(f"Compare {len(left):,} customers who left after 36–59 months with "
          f"{len(stayed):,} who were still customers after at least 60 months.")
    for label, column, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ):
        groups = [ezr.adds((row[column] for row in cohort), ezr.Sym())
                  for cohort in (left, stayed)]
        if all(group.n for group in groups):
            a, b = (group.has.get(value, 0) / group.n for group in groups)
            print(f"  {label} — {a:.1%} of those who left vs {b:.1%} of those who stayed.")
    a, b = (median(row[BILL] for row in cohort if row[BILL] != "?")
            for cohort in (left, stayed))
    print(f"  Median monthly bill — ${a:,.2f} vs ${b:,.2f}.")
    print("Contract length stands out. Use month-to-month status to flag established "
          "customers for retention outreach. These profiles describe recorded outcomes.")


def adjusted_billing_gap(customers):
    strata = defaultdict(lambda: defaultdict(ezr.Sym))
    for row in customers:
        tenure, contract, internet = (row[name] for name in ("tenure", "contract", "internetService"))
        if "?" not in (tenure, contract, internet):
            ezr.add(strata[tenure // 12, contract, internet][row["paperlessBilling"]], row["churn"])
    total = 0
    weighted_gap = 0
    for group in strata.values():
        paperless, paper = group["Yes"], group["No"]
        if paperless.n and paper.n:
            size = paperless.n + paper.n
            total += size
            weighted_gap += size * (churn_rate(paperless) - churn_rate(paper))
    return weighted_gap / total if total else None, total


def describe_billing(customers):
    demographics = defaultdict(list)
    for row in customers:
        key = tuple(row[name] for name in ("SeniorCitizen", "partner", "dependents"))
        if "?" not in key:
            demographics[key].append(row)

    overall = churn_rate(ezr.adds((row["churn"] for row in customers), ezr.Sym()))
    print("\n2. Is paperless billing linked to more churn in high-risk demographics?")
    print(f"High-risk groups are combinations of senior status, partner status and "
          f"dependents with churn above the overall {overall:.1%} rate.")
    print("The adjusted gap compares billing types within the same contract, internet "
          "service and 12-month tenure band. Only groups with both billing types count, "
          "and larger groups carry more weight.")
    for (senior, partner, dependents), cohort in demographics.items():
        outcomes = ezr.adds((row["churn"] for row in cohort), ezr.Sym())
        if churn_rate(outcomes) <= overall:
            continue
        print(f"  {'Seniors' if senior else 'Non-seniors'}, "
              f"{'with' if partner == 'Yes' else 'without'} a partner, "
              f"{'with' if dependents == 'Yes' else 'without'} dependents — {describe(outcomes)}.")
        for value, label in (("Yes", "Paperless"), ("No", "Paper")):
            group = ezr.adds((row["churn"] for row in cohort if row["paperlessBilling"] == value),
                             ezr.Sym())
            if group.n:
                print(f"    {label} bills — {describe(group)}.")
        gap, count = adjusted_billing_gap(cohort)
        if count:
            print(f"    Adjusted paperless minus paper gap — {gap * 100:+.1f} percentage "
                  f"points across {count:,} comparable customers.")
    print("These comparisons show associations. The records cannot tell us whether "
          "switching a customer to paperless billing would change their chance of leaving.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    describe_tenure(customers)
    describe_billing(customers)


if __name__ == "__main__":
    main()
