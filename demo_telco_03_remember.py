"""Summarize observed churn by phone lines and by low-cost contract group."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_MONTHLY_BILL = 25
CONTRACTS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
}


def churn_summary(rows):
    """Return the churn rate, departures, and known outcomes."""
    outcomes = ezr.adds(rows, ezr.Sym("churn"))
    left = outcomes.has.get("Yes", 0)
    return left / outcomes.n, left, outcomes.n


def describe(summary):
    rate, left, total = summary
    return f"{rate:.1%} left ({left:,} of {total:,})"


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    lines, contract, bill, churn = (
        table.names.index(name)
        for name in ("multipleLines", "contract", "MonthlyCharges-", "churn")
    )
    rows = [row for row in table.rows if row[churn] in ("Yes", "No")]

    single = churn_summary(row[churn] for row in rows if row[lines] == "No")
    multiple = churn_summary(row[churn] for row in rows if row[lines] == "Yes")
    print("Are customers with more phone lines less likely to leave?")
    print(f"  One line: {describe(single)}.")
    print(f"  Multiple lines: {describe(multiple)}.")
    difference = 100 * (multiple[0] - single[0])
    print(f"  No. Customers with multiple lines left {difference:.1f} percentage points more often.")
    print("  This comparison includes phone customers only and shows an association.")

    print("\nWho should be lowest priority for retention promotions?")
    print(f"  We define a low bill as ${LOW_MONTHLY_BILL} per month or less.")
    low_bill_rows = [
        row for row in rows if row[bill] != "?" and row[bill] <= LOW_MONTHLY_BILL
    ]
    groups = sorted(
        (churn_summary(row[churn] for row in low_bill_rows if row[contract] == code), label)
        for code, label in CONTRACTS.items()
    )
    lowest, label = groups[0]
    print(f"  {label} customers with low bills are the lowest priority: {describe(lowest)}.")
    for summary, label in groups[1:]:
        print(f"  For comparison, low-bill {label.lower()} customers: {describe(summary)}.")
    print(f"  Across all customers, {describe(churn_summary(row[churn] for row in rows))}.")


if __name__ == "__main__":
    main()
