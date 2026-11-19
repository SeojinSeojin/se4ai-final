"""Summarize observed churn by phone plan and low-bill contract group."""

from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_BILL = 35


def churn_summary(rows, churn_at):
    return ezr.adds((row[churn_at] for row in rows), ezr.Sym("churn"))


def describe(label, summary):
    if summary.n == 0:
        print(f"  {label} — no known churn outcomes")
        return
    left = summary.has.get("Yes", 0)
    print(f"  {label} — {left:,} of {summary.n:,} left ({left / summary.n:.1%})")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {column.txt: column.at for column in table.cols.values()}
    churn_at = columns["churn"]
    lines_at = columns["multipleLines"]
    monthly_at = columns["MonthlyCharges-"]
    contract_at = columns["contract"]

    print("Are customers with more phone lines less likely to leave?")
    for value, label in (
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ):
        describe(label, churn_summary(
            (row for row in table.rows if row[lines_at] == value), churn_at
        ))
    print("  No. Multiple-line customers left slightly more often than single-line")
    print("  customers. These are observed rates and do not show a causal effect.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"  Using ${LOW_MONTHLY_BILL} or less per month as the low-bill cutoff:")
    low_bill = [
        row for row in table.rows
        if row[monthly_at] != "?" and row[monthly_at] <= LOW_MONTHLY_BILL
    ]
    for value, label in (
        ("Two_year", "Two-year contract"),
        ("One_year", "One-year contract"),
        ("Month_to_month", "Month-to-month contract"),
    ):
        describe(label, churn_summary(
            (row for row in low_bill if row[contract_at] == value), churn_at
        ))
    print("  Give the lowest priority to customers on two-year contracts who")
    print(f"  pay ${LOW_MONTHLY_BILL} or less per month. They rarely left in this dataset.")


if __name__ == "__main__":
    main()
