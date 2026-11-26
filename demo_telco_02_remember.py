"""Show the highest monthly bills and churn by household group."""

from collections import Counter

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SERVICES, display


def print_highest_bills(rows):
    charge = "MonthlyCharges-"
    ranked = sorted(
        (row for row in rows if row[charge] is not None),
        key=lambda row: (-row[charge], row["customerID"] or ""),
    )
    print("Which customers pay the highest monthly bills?")
    if not ranked:
        print("  No monthly bills were recorded.")
        return

    print("The five highest monthly bills, including any ties for fifth.")
    cutoff = ranked[min(4, len(ranked) - 1)][charge]
    for row in ranked:
        if row[charge] < cutoff:
            break
        services = ", ".join(
            f"{label} ({display(row[field]) if row[field] is not None else 'unknown'})"
            for field, label in SERVICES.items()
        )
        print(f"  {row['customerID']} | ${row[charge]:,.2f}/month | {services}")


def print_household_churn(rows):
    labels = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner only",
        ("No", "Yes"): "Dependents only",
        ("No", "No"): "Neither a partner nor dependents",
    }
    counts = Counter(
        (row["partner"], row["dependents"], row["churn"]) for row in rows
    )
    print("\nHow does churn differ by household group?")
    print("Percentages show the share who left among customers with known churn status.")
    for (partner, dependents), label in labels.items():
        left = counts[partner, dependents, "Yes"]
        total = left + counts[partner, dependents, "No"]
        result = f"{left / total:.1%} left ({left:,} of {total:,})" if total else "No known outcomes"
        print(f"  {label} | {result}")


def main():
    rows = [row for _, row in read_moot(DATA)]
    print_highest_bills(rows)
    print_household_churn(rows)


if __name__ == "__main__":
    main()
