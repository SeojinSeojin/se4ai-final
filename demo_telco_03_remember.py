"""Compare churn by phone lines and identify low-priority promotion groups."""
from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, customers
from demo_telco_02_remember import MONTHLY


def main():
    rows = [row for _, row in customers(DATA) if row["churn"] in ("Yes", "No")]

    print("1. Are customers with more phone lines less likely to leave?")
    lines = defaultdict(Counter)
    for row in rows:
        lines[row["multipleLines"]][row["churn"]] += 1

    rates = {}
    for group, label in (
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ):
        counts = lines[group]
        total = sum(counts.values())
        if total:
            left = counts["Yes"]
            rates[group] = left / total
            print(f"  {label} — {rates[group]:.1%} ({left:,} of {total:,} left)")

    if {"Yes", "No"} <= rates.keys():
        difference = (rates["Yes"] - rates["No"]) * 100
        if difference > 0:
            print(f"No. Customers with multiple lines left {difference:.1f} percentage points more often.")
        elif difference < 0:
            print(f"Yes. Customers with multiple lines left {-difference:.1f} percentage points less often.")
        else:
            print("Both groups left at the same rate.")
        print("These figures compare how often customers left in the records.")
    else:
        print("The comparison requires records for both one-line and multiple-line customers.")

    print("\n2. Which customers are lowest priority for promotions?")
    billed = sorted(row[MONTHLY] for row in rows if row[MONTHLY] is not None)
    if not billed:
        print("No monthly bills are recorded for customers with known churn.")
        return

    cutoff = billed[(len(billed) - 1) // 4]
    print(f"Low bills are about the cheapest quarter, ${cutoff:,.2f} per month or less.")
    contracts = defaultdict(Counter)
    for row in rows:
        bill, contract = row[MONTHLY], row["contract"]
        if bill is not None and bill <= cutoff and contract is not None:
            contracts[contract][row["churn"]] += 1

    print("Lowest priority means fewer than 1 in 100 customers in the group left.")
    for contract, counts in contracts.items():
        left, total = counts["Yes"], sum(counts.values())
        rate = left / total
        label = contract.replace("_", "-").capitalize()
        priority = " — lowest promotion priority" if rate < 0.01 else ""
        print(f"  {label} contracts — {rate:.1%} ({left:,} of {total:,} left){priority}")


if __name__ == "__main__":
    main()
