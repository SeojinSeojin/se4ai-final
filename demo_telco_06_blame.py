"""Summarize observed tenure and paperless billing patterns in the telco data."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Pick one customer-facing indicator per feature before comparing the cohorts.
INDICATORS = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("internetService", "Fiber_optic", "Fiber internet"),
    ("onlineSecurity", "No", "Internet service without online security"),
    ("onlineBackup", "No", "Internet service without online backup"),
    ("techSupport", "No", "Internet service without tech support"),
    ("deviceProtection", "No", "Internet service without device protection"),
    ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ("paperlessBilling", "Yes", "Uses paperless billing"),
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            customer = {}
            for header, value in raw.items():
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = value.strip()
                if value in {"", "?"}:
                    customer[name] = None
                elif name[0].isupper() or name == "tenure":
                    # The lowercase tenure field contains a count of months.
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def share(customers, field, category):
    known = [customer[field] for customer in customers if customer[field] is not None]
    return known.count(category) / len(known)


def compare_tenure(customers):
    leavers, longer_stayers, same_band = [], [], []
    for customer in customers:
        months = customer["tenure"]
        if months is None:
            continue
        if 36 <= months < 60:
            cohort = leavers if customer["churn"] == "Yes" else same_band
            cohort.append(customer)
        elif months >= 60 and customer["churn"] == "No":
            longer_stayers.append(customer)

    print("1. What separates customers who leave after several years?")
    print(f"   Compared {len(leavers):,} customers who left at 36–59 months with "
          f"{len(longer_stayers):,} still active at 60 months or more.")
    print(f"   The middle column shows {len(same_band):,} active customers at "
          "36–59 months for a closer tenure comparison.")
    print(f"   {'Largest gaps vs. 60+ month group':<43} {'Left':>7} "
          f"{'Active 36–59':>13} {'Active 60+':>11}")

    comparisons = []
    for field, category, label in INDICATORS:
        left = share(leavers, field, category)
        active_same = share(same_band, field, category)
        active_long = share(longer_stayers, field, category)
        comparisons.append((abs(left - active_long), label, left, active_same, active_long))
    for _, label, left, active_same, active_long in sorted(comparisons, reverse=True)[:5]:
        print(f"   {label:<43} {left:>7.1%} {active_same:>13.1%} {active_long:>11.1%}")

    charges = [
        median(c["MonthlyCharges"] for c in group if c["MonthlyCharges"] is not None)
        for group in (leavers, same_band, longer_stayers)
    ]
    left_bill, same_bill, long_bill = [f"${charge:,.2f}" for charge in charges]
    print(f"   {'Typical monthly bill (median)':<43} {left_bill:>7} "
          f"{same_bill:>13} {long_bill:>11}")
    print("   If outreach is limited, start by testing it with long-tenured "
          "customers on month-to-month contracts.")


def compare_billing(customers):
    demographics = ("SeniorCitizen", "partner", "dependents")
    groups = defaultdict(Counter)
    overall = share(customers, "churn", "Yes")
    for customer in customers:
        key = tuple(customer[field] for field in demographics)
        if None not in key:
            groups[key][customer["paperlessBilling"], customer["churn"]] += 1

    print("\n2. Is churn higher with paperless billing in high-risk groups?")
    print(f"   Yes, in the groups shown here. High risk means the group's overall "
          f"churn exceeds the company-wide rate of {overall:.1%}.")
    print("   Groups are defined by senior status, partner status, and dependents.")
    print(f"   {'Group':<43} {'Paperless':>14} {'Non-paperless':>15} {'Gap':>10}")
    for (senior, partner, dependents), counts in sorted(groups.items()):
        churned = sum(count for (_, outcome), count in counts.items() if outcome == "Yes")
        if churned / sum(counts.values()) <= overall:
            continue
        paperless, nonpaperless = [counts[b, "Yes"] + counts[b, "No"] for b in ("Yes", "No")]
        label = ", ".join((
            "Senior" if senior else "Non-senior",
            "partner" if partner == "Yes" else "no partner",
            "dependents" if dependents == "Yes" else "no dependents",
        ))
        if not paperless or not nonpaperless:
            print(f"   {label:<43} Too few billing options represented")
            continue
        paperless_rate = counts["Yes", "Yes"] / paperless
        nonpaperless_rate = counts["No", "Yes"] / nonpaperless
        print(f"   {label:<43} {paperless_rate:>6.1%} ({paperless:>5,}) "
              f"{nonpaperless_rate:>7.1%} ({nonpaperless:>5,}) "
              f"{100 * (paperless_rate - nonpaperless_rate):>+7.1f} pp")
    print("   Parentheses show customer counts. Gaps are in percentage points.")
    print("   These are observed differences. Contract terms, tenure, or payment "
          "method may explain some of the billing gap. Use billing as a signal "
          "for outreach before considering any billing change.")


def main():
    customers = list(read_customers())
    compare_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
