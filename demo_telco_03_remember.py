"""Compare churn by phone-line status and identify low-priority accounts."""

from collections import defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import DATA, label


def report(title, outcomes):
    if not outcomes.n:
        print(f"  {title} — no recorded outcomes")
        return
    left = outcomes.has.get("Yes", 0)
    print(f"  {title} — {left / outcomes.n:.1%} ({left:,} of {outcomes.n:,} left)")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    lines_at, churn_at, bill_at, contract_at = (
        table.names.index(name)
        for name in ("multipleLines", "churn", "MonthlyCharges-", "contract")
    )
    bills = [row[bill_at] for row in table.rows if row[bill_at] != "?"]
    low_bill = quantiles(bills, n=4)[0]

    by_lines = defaultdict(ezr.Sym)
    by_contract = defaultdict(ezr.Sym)
    for row in table.rows:
        churn = row[churn_at]
        if churn in ("Yes", "No"):
            ezr.add(by_lines[row[lines_at]], churn)
            bill, contract = row[bill_at], row[contract_at]
            if bill != "?" and bill <= low_bill and contract != "?":
                ezr.add(by_contract[contract], churn)

    print("Are customers with more phone lines less likely to leave?")
    for status, title in (
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ):
        report(title, by_lines[status])
    single, multiple = by_lines["No"], by_lines["Yes"]
    if single.n and multiple.n:
        difference = multiple.has.get("Yes", 0) / multiple.n - single.has.get("Yes", 0) / single.n
        if round(difference * 100, 1):
            answer, direction = ("No", "higher") if difference > 0 else ("Yes", "lower")
            print(f"  {answer}. Churn was {abs(difference) * 100:.1f}"
                  f" percentage points {direction} with multiple lines in this snapshot.")
        else:
            print("  Churn was about the same for customers with one line and multiple lines.")
        print("  These rates describe what happened and do not establish the effect of adding a line.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"  Low-paying means a monthly bill of ${low_bill:.2f} or less, the bottom quarter.")
    print("  Among low-paying customers, these contract groups had the least churn:")
    ranked = sorted(by_contract, key=lambda contract: (
        by_contract[contract].has.get("Yes", 0) / by_contract[contract].n,
        contract,
    ))
    for contract in ranked:
        report(f"{label(contract).replace(' year', '-year')} contract", by_contract[contract])
    if ranked:
        contract = label(ranked[0]).lower().replace(" year", "-year")
        print(f"  Put customers paying ${low_bill:.2f} or less on {contract} contracts")
        print("  at the bottom of the promotion list. They had the lowest observed churn.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
