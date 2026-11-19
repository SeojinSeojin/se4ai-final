"""List the highest monthly bills and compare churn by household group."""

from collections import Counter
from itertools import product
from pathlib import Path

import ezr
from demo_telco_01_remember import FIELDS, label


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    rows = list(source)

    print("Which customers pay the highest monthly bills?")
    monthly = columns["MonthlyCharges-"]
    billed = sorted((row for row in rows if row[monthly] != "?"),
                    key=lambda row: row[monthly], reverse=True)
    services = {field: title for field, title in FIELDS.items()
                if field not in {"contract", "paymentMethod", "paperlessBilling"}}
    if billed:
        print("Top five customers by monthly bill, including any ties for fifth.")
        cutoff = billed[min(5, len(billed)) - 1][monthly]
        for row in billed:
            if row[monthly] < cutoff:
                break
            print(f"- {row[columns['customerID']]} pays ${row[monthly]:,.2f} per month.")
            profile = []
            for field, title in services.items():
                value = row[columns[field]]
                profile.append(f"{title}: {label(value) if value != '?' else 'Unknown'}")
            print("  " + ", ".join(profile))
    else:
        print("No monthly bills are recorded.")

    print("\nHow often did customers with and without partners and dependents leave?")
    print("Rates show the share who left in this dataset. Each group uses customers "
          "with known partner, dependent, and churn status.")
    partner, dependents, churn = (columns[field]
                                  for field in ("partner", "dependents", "churn"))
    counts = Counter((row[partner], row[dependents], row[churn]) for row in rows)
    rates = []
    for has_partner, has_dependents in product(("No", "Yes"), repeat=2):
        left = counts[has_partner, has_dependents, "Yes"]
        total = left + counts[has_partner, has_dependents, "No"]
        group = ("With a partner" if has_partner == "Yes" else "Without a partner")
        group += " and with dependents" if has_dependents == "Yes" else " and without dependents"
        if total:
            rates.append((left / total, group, left, total))
        else:
            print(f"- {group} — no customers with known churn status.")

    for rate, group, left, total in sorted(rates, reverse=True):
        print(f"- {group} — {rate:.1%} left ({left:,} of {total:,}).")


if __name__ == "__main__":
    main()
