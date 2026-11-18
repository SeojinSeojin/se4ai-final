"""Show the largest monthly bills and churn by household group."""

from collections import Counter
from itertools import product

from demo_telco_01_remember import ADD_ONS, DATA, display, read_customers


MONTHLY = "MonthlyCharges-"
SERVICE_FLAGS = {"phoneService": "Phone service", "multipleLines": "Multiple lines", **ADD_ONS}


def print_highest_bills(rows):
    print("1. Which customers have the highest monthly bills?")
    ranked = sorted(
        (row for row in rows if row[MONTHLY] is not None),
        key=lambda row: (-row[MONTHLY], row["customerID"] or ""),
    )
    if not ranked:
        print("  No monthly bills were recorded.")
        return

    limit = min(10, len(ranked))
    cutoff = ranked[limit - 1][MONTHLY]
    print(f"  Top {limit} recorded monthly bills, including any ties at the cutoff.")
    for row in ranked:
        if row[MONTHLY] < cutoff:
            break
        internet = row["internetService"]
        services = []
        if internet != "No":
            services.append(f"{display(internet)} internet" if internet else "Internet type unknown")
        services.extend(label for field, label in SERVICE_FLAGS.items() if row[field] == "Yes")
        if any(row[field] is None for field in SERVICE_FLAGS):
            services.append("Some service details missing")
        print(f"  {row['customerID'] or 'Unknown ID'} — ${row[MONTHLY]:,.2f}/month "
              f"— {', '.join(services) or 'No services listed'}")


def print_household_churn(rows):
    print("\n2. How does churn differ by partner and dependent status?")
    counts = Counter((row["partner"], row["dependents"], row["churn"]) for row in rows)
    included = 0
    for partner, dependents in product(("Yes", "No"), repeat=2):
        left = counts[partner, dependents, "Yes"]
        total = left + counts[partner, dependents, "No"]
        included += total
        result = f"{left / total:.1%} ({left:,} of {total:,} left)" if total else "No records"
        print(f"  Partner {partner.lower()}, dependents {dependents.lower()} — {result}")
    if included < len(rows):
        print(f"  Excluded {len(rows) - included:,} records with unknown household or churn status.")
    print("  These rates show the share of customers who left in this dataset.")


def main():
    rows = [row for _, row in read_customers(DATA)]
    print_highest_bills(rows)
    print_household_churn(rows)


if __name__ == "__main__":
    main()
