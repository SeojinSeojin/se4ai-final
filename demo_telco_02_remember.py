"""Report the highest monthly bills and churn by household group."""

from collections import defaultdict

import ezr
from demo_telco_01_remember import DATA, SERVICES


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]

    print("Which customers have the highest monthly bills?")
    charges = "MonthlyCharges-"
    ranked = sorted(
        (row for row in customers if row[charges] != "?"),
        key=lambda row: row[charges],
        reverse=True,
    )
    if ranked:
        print("Top five customer bills, including any ties at the cutoff.")
        cutoff = ranked[min(5, len(ranked)) - 1][charges]
        for row in ranked:
            if row[charges] < cutoff:
                break
            services = [label for field, label in SERVICES.items() if row[field] == "Yes"]
            internet = row["internetService"]
            if internet not in ("No", "?"):
                services.append(f"{internet.replace('_', ' ')} internet")
            print(f"  {row['customerID']} — ${row[charges]:,.2f}/month — "
                  f"{', '.join(services) or 'No active services listed'}")
    else:
        print("No monthly bills were recorded.")

    print("\nHow often did customers leave by partner and dependent status?")
    groups = defaultdict(ezr.Num)
    for row in customers:
        if all(row[field] in ("Yes", "No") for field in ("partner", "dependents", "churn")):
            ezr.add(groups[row["partner"], row["dependents"]], row["churn"] == "Yes")

    labels = {
        ("Yes", "Yes"): "Partner and dependents",
        ("Yes", "No"): "Partner, no dependents",
        ("No", "Yes"): "No partner, with dependents",
        ("No", "No"): "No partner or dependents",
    }
    print("Observed share who left among customers with all three statuses recorded.")
    for group, label in labels.items():
        if group in groups:
            summary = groups[group]
            rate = ezr.mid(summary)
            print(f"  {label} — {rate:.1%} ({round(rate * summary.n):,} of {summary.n:,} left)")
        else:
            print(f"  {label} — no records")
    if len(groups) > 1:
        highest = max(groups, key=lambda group: ezr.mid(groups[group]))
        lowest = min(groups, key=lambda group: ezr.mid(groups[group]))
        gap = ezr.mid(groups[highest]) - ezr.mid(groups[lowest])
        if gap:
            print(f"  Churn was highest for customers with the status “{labels[highest]}” "
                  f"and lowest for “{labels[lowest]},” a gap of {gap * 100:.1f} percentage points.")


if __name__ == "__main__":
    main()
