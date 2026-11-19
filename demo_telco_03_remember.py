"""Compare churn by phone lines and identify low-priority promotion groups."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import summarize


def churn_stats(outcomes):
    counts = summarize(outcomes)
    left = counts.has.get("Yes", 0)
    return left / counts.n, left, counts.n


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]

    by_lines = defaultdict(list)
    for row in known:
        by_lines[row["multipleLines"]].append(row["churn"])

    print("Are customers with more phone lines less likely to switch?")
    rates = {}
    for value, label in (("No", "One line"), ("Yes", "Multiple lines"),
                         ("No_phone_service", "No phone service")):
        if by_lines[value]:
            rate, left, total = churn_stats(by_lines[value])
            rates[value] = rate
            print(f"  {label} — {rate:.1%} ({left:,} of {total:,} left)")
    if {"No", "Yes"} <= rates.keys():
        difference = (rates["Yes"] - rates["No"]) * 100
        if difference:
            direction = "higher" if difference > 0 else "lower"
            print(f"Customers with multiple lines had a {abs(difference):.1f} percentage "
                  f"point {direction} churn rate in this snapshot.")
        else:
            print("Customers with one line and multiple lines had the same churn rate.")
    else:
        print("There are too few known line groups to compare.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    bill = "MonthlyCharges-"
    bills = sorted(row[bill] for row in rows if row[bill] != "?")
    if not bills:
        print("No monthly bills are available.")
        return
    cutoff = bills[(len(bills) - 1) // 4]
    print(f"Low-paying means the bottom quarter of monthly bills, including ties "
          f"(US$ {cutoff:,.2f} or less).")
    groups = defaultdict(list)
    for row in known:
        contract, internet = row["contract"], row["internetService"]
        if row[bill] != "?" and row[bill] <= cutoff and "?" not in (contract, internet):
            groups[contract, internet].append(row["churn"])

    candidates = []
    for (contract, internet), outcomes in groups.items():
        rate, left, total = churn_stats(outcomes)
        if total >= 50 and rate <= 0.05:
            candidates.append((rate, left, total, contract, internet))

    print("Lowest priority first among groups with at least 50 customers "
          "and 5% or lower observed churn.")
    for rate, left, total, contract, internet in sorted(candidates):
        service = "no internet service" if internet == "No" else f"{internet.replace('_', ' ')} internet"
        print(f"  {contract.replace('_', '-')} contract, {service} — "
              f"{rate:.1%} ({left:,} of {total:,} left)")
    if not candidates:
        print("  No groups met both thresholds.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
