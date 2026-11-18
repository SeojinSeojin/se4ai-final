"""Compare churn by phone lines and find low-bill customers with low churn."""

from collections import Counter
from pathlib import Path

import ezr
from demo_telco_01_remember import readable


def report_rate(label, counts):
    left = counts["Yes"]
    total = sum(counts.values())
    if total:
        print(f"  {label} — {left / total:.1%} left ({left:,} of {total:,})")
        return left / total
    print(f"  {label} — no known churn outcomes")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: index for index, name in enumerate(source.names)}
    phone, lines, churn, bill, contract = (
        columns[name] for name in
        ("phoneService", "multipleLines", "churn", "MonthlyCharges-", "contract")
    )
    known = [row for row in source.rows if row[churn] in ("Yes", "No")]

    print("Are customers with more phone lines less likely to switch?")
    single, multiple = (
        report_rate(label, Counter(row[churn] for row in known
                                   if row[phone] == "Yes" and row[lines] == value))
        for value, label in (("No", "One phone line"), ("Yes", "Multiple phone lines"))
    )
    if single is not None and multiple is not None:
        difference = (multiple - single) * 100
        if difference:
            direction = "higher" if difference > 0 else "lower"
            print(f"  The observed churn rate for multiple lines was {abs(difference):.1f} "
                  f"percentage points {direction}. This comparison cannot establish cause.")
        else:
            print("  Both groups had the same observed churn rate.")
    print("  This comparison covers customers with phone service and known line and churn status.")

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    bills = sorted(row[bill] for row in source.rows if row[bill] != "?")
    if not bills:
        print("  The file has no known monthly bills.")
        return
    cutoff = bills[(len(bills) - 1) // 4]
    print(f"  Low-paying means a monthly bill of ${cutoff:,.2f} or less "
          "(the bottom quarter, including ties).")
    segments = {}
    for row in known:
        if row[bill] != "?" and row[bill] <= cutoff and row[contract] != "?":
            segments.setdefault(row[contract], Counter())[row[churn]] += 1

    for name, counts in sorted(segments.items(), key=lambda item: item[1]["Yes"] / sum(item[1].values())):
        rate = report_rate(f"{readable(name).capitalize().replace(' ', '-')} contract", counts)
        if rate <= 0.01:
            print("    Lowest promotion priority under a cutoff of 1% observed churn.")
    if not any(counts["Yes"] / sum(counts.values()) <= 0.01 for counts in segments.values()):
        print("  No contract group met the cutoff of 1% observed churn.")


if __name__ == "__main__":
    main()
