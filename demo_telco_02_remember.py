"""Show John the highest monthly bills and observed churn by household."""
from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, SERVICES, customers

MONTHLY = "MonthlyCharges-"


def main():
    rows = [row for _, row in customers(DATA)]
    billed = sorted(
        (row for row in rows if row[MONTHLY] is not None),
        key=lambda row: (-row[MONTHLY], row["customerID"]),
    )

    print("1. Which customers pay the most each month?")
    if billed:
        print("Top 10 by monthly bill, including any ties at the cutoff.")
        cutoff = billed[min(10, len(billed)) - 1][MONTHLY]
        for row in billed:
            if row[MONTHLY] < cutoff:
                break
            services = [label for field, label in SERVICES.items() if row[field] == "Yes"]
            if row["internetService"] in ("DSL", "Fiber_optic"):
                internet = row["internetService"].replace("_", " ")
                services.insert(0, f"{internet} internet")
            print(f"  {row['customerID']} | ${row[MONTHLY]:,.2f} | {', '.join(services) or 'No services listed'}")
    else:
        print("  No monthly bills are recorded.")

    print("\n2. How often did customers with partners or dependents leave?")
    groups = defaultdict(Counter)
    for row in rows:
        if all(row[field] in ("Yes", "No") for field in ("partner", "dependents", "churn")):
            groups[row["partner"], row["dependents"]][row["churn"]] += 1

    labels = {
        ("No", "No"): "Neither a partner nor dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("Yes", "Yes"): "Both a partner and dependents",
    }
    print("Share who left in the data, among customers with all three answers recorded.")
    for group, label in labels.items():
        counts = groups[group]
        left = counts["Yes"]
        total = left + counts["No"]
        result = f"{left / total:.1%} ({left:,} of {total:,} left)" if total else "No records"
        print(f"  {label} | {result}")


if __name__ == "__main__":
    main()
