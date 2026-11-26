"""Describe long-tenure churn and paperless billing in the telco snapshot."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for raw in reader:
            customer = {}
            for header, cell in raw.items():
                if header.endswith("X"):
                    continue
                value = cell.strip()
                name = header.rstrip("+-")
                if value in ("", "?"):
                    customer[name] = None
                elif header[0].isupper() or name == "tenure":
                    # Tenure is recorded in months despite its lowercase header.
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in ("Yes", "No"):
                yield customer


def share(customers, column, value):
    known = [row[column] for row in customers if row[column] is not None]
    if not known:
        return "n/a"
    return f"{sum(item == value for item in known) / len(known):.1%}"


def long_tenure(customers):
    leavers, peers, longer = [], [], []
    for row in customers:
        months = row["tenure"]
        if months is None:
            continue
        if 36 <= months < 60:
            (leavers if row["churn"] == "Yes" else peers).append(row)
        elif months >= 60 and row["churn"] == "No":
            longer.append(row)

    print("1. What sets apart customers who leave after several years?")
    print("   Several years means 36–59 months. Longer means 60 months or more.")
    print("   The middle column compares customers in the same tenure range.")
    print()
    print(f"   {'Customer characteristic':<32}{'Left 36–59 mo':>15}"
          f"{'Stayed 36–59 mo':>18}{'Stayed 60+ mo':>17}")
    print(f"   {'Customers':<32}{len(leavers):>15,}{len(peers):>18,}{len(longer):>17,}")
    groups = (leavers, peers, longer)
    for label, column, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ):
        left, peer, long = (share(group, column, value) for group in groups)
        print(f"   {label:<32}{left:>15}{peer:>18}{long:>17}")
    charges = []
    for group in groups:
        known = [row["MonthlyCharges"] for row in group if row["MonthlyCharges"] is not None]
        charges.append(f"${median(known):.2f}" if known else "n/a")
    print(f"   {'Typical monthly bill (median)':<32}{charges[0]:>15}"
          f"{charges[1]:>18}{charges[2]:>17}")
    print("   Month-to-month plans stand out even among customers with similar tenure.")
    print("   If outreach is limited, start with long-tenure customers on those plans.")


def billing_comparison(customers):
    billing = ("Yes", "No")
    counts = {choice: [0, 0] for choice in billing}
    strata = defaultdict(lambda: {choice: [0, 0] for choice in billing})
    for row in customers:
        choice = row["paperlessBilling"]
        if choice not in counts:
            continue
        left = row["churn"] == "Yes"
        counts[choice][0] += left
        counts[choice][1] += 1
        months, contract, internet = row["tenure"], row["contract"], row["internetService"]
        if months is None or contract is None or internet is None:
            continue
        tenure_band = sum(months >= cutoff for cutoff in (12, 36, 60))
        cell = strata[tenure_band, contract, internet][choice]
        cell[0] += left
        cell[1] += 1

    observed = []
    for choice in billing:
        left, total = counts[choice]
        observed.append(f"{left / total:.1%} ({left:,}/{total:,})" if total else "n/a")
    print(f"     Observed churn   Paperless {observed[0]}   Paper billing {observed[1]}")

    weighted = dict.fromkeys(billing, 0.0)
    covered = 0
    for cell in strata.values():
        if any(cell[choice][1] < 5 for choice in billing):
            continue
        weight = sum(cell[choice][1] for choice in billing)
        covered += weight
        for choice in billing:
            left, total = cell[choice]
            weighted[choice] += weight * left / total
    if not covered:
        print("     Too few comparable customers to estimate adjusted rates.")
        return
    paperless, paper = (weighted[choice] / covered for choice in billing)
    gap = 100 * (paperless - paper)
    print(f"     Adjusted churn   Paperless {paperless:.1%}   Paper billing {paper:.1%}"
          f"   Gap {gap:+.1f} percentage points ({covered:,}/{len(customers):,} customers)")


def paperless_billing(customers):
    print("\n2. Does paperless billing increase churn risk in higher-risk groups?")
    print(f"   Overall churn is {share(customers, 'churn', 'Yes')}.")
    print("   The groups below can overlap.")
    print("   Adjusted rates compare customers within the same contract, internet service,")
    print("   and tenure band (under 12, 12–35, 36–59, or 60+ months). Each comparison")
    print("   requires at least five customers per billing option. Both rates use the")
    print("   same mix of comparable customers.")
    groups = (
        ("Senior citizens", [row for row in customers if row["SeniorCitizen"] == 1]),
        ("Customers with neither a partner nor dependents", [
            row for row in customers if row["partner"] == row["dependents"] == "No"
        ]),
    )
    for label, group in groups:
        print(f"\n   {label} ({share(group, 'churn', 'Yes')} churn overall in this group)")
        billing_comparison(group)

    print("\n   The snapshot can show a link between paperless billing and churn.")
    print("   It cannot tell us whether switching customers to paper bills would keep them.")


def main():
    customers = list(load_customers())
    print(f"Customer churn review ({len(customers):,} accounts with known churn status)\n")
    long_tenure(customers)
    paperless_billing(customers)


if __name__ == "__main__":
    main()
