"""Summarize observed churn for John's retention campaign."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_BILL = 25
RARE_CHURN = 0.01
MIN_GROUP_SIZE = 100


def churn_rate(group):
    return group.has.get("Yes", 0) / group.n


def churn_summary(group):
    return f"{group.has.get('Yes', 0):,} of {group.n:,} left ({churn_rate(group):.1%})"


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    phone, lines, contract, internet, monthly, churn = (
        header.index(name)
        for name in (
            "phoneService", "multipleLines", "contract", "internetService",
            "MonthlyCharges-", "churn",
        )
    )
    all_customers = ezr.Sym("churn")
    by_line_count = defaultdict(ezr.Sym)
    low_bill_groups = defaultdict(ezr.Sym)

    for row in rows:
        outcome = row[churn]
        if outcome not in ("Yes", "No"):
            continue
        ezr.add(all_customers, outcome)
        if row[phone] == "Yes" and row[lines] in ("Yes", "No"):
            ezr.add(by_line_count[row[lines]], outcome)
        if (row[monthly] != "?" and row[monthly] <= LOW_MONTHLY_BILL
                and row[contract] != "?" and row[internet] != "?"):
            ezr.add(low_bill_groups[row[contract], row[internet]], outcome)

    single, multiple = by_line_count["No"], by_line_count["Yes"]
    difference = churn_rate(multiple) - churn_rate(single)
    print("Are customers with more lines less likely to switch?")
    print(f"  One phone line: {churn_summary(single)}.")
    print(f"  Multiple phone lines: {churn_summary(multiple)}.")
    direction = "lower" if difference < 0 else "higher"
    verdict = "Yes" if difference < 0 else "No"
    print(f"  {verdict}. In this data, the rate for customers with multiple lines was "
          f"{abs(difference) * 100:.1f} percentage points {direction}.")
    print("  The comparison covers customers with phone service.")

    print("\nWho pays little and almost never leaves?")
    print(f"  We looked for groups of at least {MIN_GROUP_SIZE} customers paying "
          f"${LOW_MONTHLY_BILL} or less per month, with at most {RARE_CHURN:.0%} leaving.")
    print(f"  Across all customers with a known outcome, {churn_summary(all_customers)}.")
    contract_labels = {
        "Month_to_month": "month-to-month contracts",
        "One_year": "one-year contracts",
        "Two_year": "two-year contracts",
    }
    internet_labels = {"No": "no internet service", "DSL": "DSL", "Fiber_optic": "fiber internet"}
    qualifying = [
        (key, group) for key, group in low_bill_groups.items()
        if group.n >= MIN_GROUP_SIZE and churn_rate(group) <= RARE_CHURN
    ]
    for (term, service), group in sorted(qualifying, key=lambda item: churn_rate(item[1])):
        print(f"  Lowest priority for retention offers: customers on "
              f"{contract_labels[term]} with {internet_labels[service]}, paying "
              f"${LOW_MONTHLY_BILL} or less per month. In this group, {churn_summary(group)}.")
    if not qualifying:
        print("  No group met those cutoffs.")


if __name__ == "__main__":
    main()
