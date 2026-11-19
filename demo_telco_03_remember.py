"""Summarize observed churn by phone lines and find low-priority segments."""

from collections import defaultdict
from math import ceil
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_SEGMENT_SIZE = 50
LOW_CHURN_RATE = 0.03
LINE_LABELS = {
    "No": "One phone line",
    "Yes": "Multiple phone lines",
    "No_phone_service": "No phone service",
}
CONTRACT_LABELS = {
    "Month_to_month": "month-to-month contract",
    "One_year": "one-year contract",
    "Two_year": "two-year contract",
}
INTERNET_LABELS = {"No": "no internet service", "DSL": "DSL", "Fiber_optic": "fiber internet"}


def churn_rate(summary):
    return summary.has.get("Yes", 0) / summary.n


def describe(summary):
    return f"{churn_rate(summary):.1%} left ({summary.has.get('Yes', 0):,} of {summary.n:,})"


def main():
    rows = ezr.csv(str(DATA))
    columns = {name.rstrip("+-"): at for at, name in enumerate(next(rows))
               if not name.endswith("X")}
    line_col, churn_col, charge_col, contract_col, internet_col = (
        columns[name] for name in
        ("multipleLines", "churn", "MonthlyCharges", "contract", "internetService")
    )

    by_lines = defaultdict(ezr.Sym)
    overall = ezr.Sym()
    bills = []
    for row in rows:
        churn = row[churn_col]
        if churn in ("Yes", "No"):
            ezr.add(overall, churn)
            if row[line_col] in LINE_LABELS:
                ezr.add(by_lines[row[line_col]], churn)
        if isinstance(row[charge_col], (int, float)):
            bills.append((row[charge_col], row[contract_col], row[internet_col], churn))

    print("Are customers with more lines less likely to leave?")
    for lines, label in LINE_LABELS.items():
        if lines in by_lines:
            print(f"  {label}: {describe(by_lines[lines])}")
    if "Yes" in by_lines and "No" in by_lines:
        gap = 100 * (churn_rate(by_lines["Yes"]) - churn_rate(by_lines["No"]))
        if gap > 0:
            print(f"  No. Churn was {gap:.1f} percentage points higher with multiple lines.")
        elif gap < 0:
            print(f"  Yes. Churn was {-gap:.1f} percentage points lower with multiple lines.")
        else:
            print("  Both groups had the same observed churn rate.")
        print("  This comparison alone cannot tell us whether adding a line changes churn.")
    else:
        print("  There are too few recorded groups to compare one line with multiple lines.")

    print("\nWho should be lowest priority for retention promotions?")
    if not bills:
        print("  No recorded monthly bills are available.")
        return
    cutoff = sorted(charge for charge, _, _, _ in bills)[ceil(len(bills) / 4) - 1]
    by_plan = defaultdict(ezr.Sym)
    for charge, contract, internet, churn in bills:
        if charge <= cutoff and "?" not in (contract, internet) and churn in ("Yes", "No"):
            ezr.add(by_plan[contract, internet], churn)

    print(f"  Start with customers paying ${cutoff:,.2f} a month or less (the bottom")
    print(f"  quarter of recorded bills, including ties). Overall, {describe(overall)}."
          if overall.n else "  quarter of recorded bills, including ties).")
    print(f"  These groups had at least {MIN_SEGMENT_SIZE} customers with a known")
    print(f"  outcome and churn of {LOW_CHURN_RATE:.0%} or less:")
    eligible = [
        (contract, internet, summary)
        for (contract, internet), summary in by_plan.items()
        if summary.n >= MIN_SEGMENT_SIZE and churn_rate(summary) <= LOW_CHURN_RATE
    ]
    for contract, internet, summary in sorted(eligible, key=lambda plan: churn_rate(plan[2])):
        contract_label = CONTRACT_LABELS.get(contract, contract)
        internet_label = INTERNET_LABELS.get(internet, internet)
        print(f"  - {contract_label.capitalize()}, {internet_label}: {describe(summary)}")
    if not eligible:
        print("  No groups met both cutoffs.")


if __name__ == "__main__":
    main()
