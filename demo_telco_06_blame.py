"""Describe long-tenure churn and compare billing groups in the Telco data."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for record in reader:
            customer = {}
            for header, raw in record.items():
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = raw.strip()
                if value in {"", "?"}:
                    customer[name] = None
                elif header[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            # This dataset spells tenure with a lowercase initial despite using months.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def churn_rate(customers):
    return sum(row["churn"] == "Yes" for row in customers) / len(customers)


def show_long_tenure(customers):
    long_tenure = [row for row in customers if row["tenure"] is not None
                   and row["tenure"] >= 36]
    left = [row for row in long_tenure if row["churn"] == "Yes"]
    stayed = [row for row in long_tenure if row["churn"] == "No"]
    print("1. What separates customers who leave after several years?")
    print("Several years means at least 36 months. Five years means at least 60 months.")
    print("  Customer characteristic       3–<5 yrs   5+ yrs   5+ yrs")
    print("                                    left      left   stayed")
    characteristics = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("No tech support", "techSupport", "No"),
        ("No online security", "onlineSecurity", "No"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ]
    groups = [
        [row for row in left if row["tenure"] < 60],
        [row for row in left if row["tenure"] >= 60],
        [row for row in stayed if row["tenure"] >= 60],
    ]
    print("  " + f"{'Customers':<30}" + "".join(f"{len(group):>9,}" for group in groups))
    for label, field, value in characteristics:
        cells = []
        for group in groups:
            known = [row for row in group if row[field] is not None]
            share = sum(row[field] == value for row in known) / len(known)
            cells.append(f"{share:>9.1%}")
        print(f"  {label:<30}" + "".join(cells))
    print("  Fiber internet, lack of online security and electronic checks were more")
    print("  common among customers who left in both tenure groups.")
    print("  Month-to-month contracts were also more common, especially among")
    print("  customers who left between three and five years.")
    print("  For a small retention pilot, start with long-tenure month-to-month")
    print("  customers and test whether outreach improves retention.")


def billing_comparison(customers):
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in customers:
        months = row["tenure"]
        if (months is None or row["contract"] is None or row["internetService"] is None
                or row["paperlessBilling"] not in {"Yes", "No"}):
            continue
        # Compare customers in the same tenure band, contract and internet category.
        band = sum(months >= cutoff for cutoff in (6, 12, 24, 36, 60))
        strata[band, row["contract"], row["internetService"]][row["paperlessBilling"]].append(row)

    weighted_gap = total_weight = 0.0
    matched = 0
    for groups in strata.values():
        paperless, paper = groups["Yes"], groups["No"]
        if not paperless or not paper:
            continue
        combined = len(paperless) + len(paper)
        # Give more weight to groups with more customers on both billing options.
        weight = len(paperless) * len(paper) / combined
        weighted_gap += weight * (churn_rate(paperless) - churn_rate(paper))
        total_weight += weight
        matched += combined
    return (weighted_gap / total_weight if total_weight else None), matched


def show_billing(customers):
    overall = churn_rate(customers)
    profiles = defaultdict(list)
    for row in customers:
        profile = row["SeniorCitizen"], row["partner"], row["dependents"]
        if None not in profile:
            profiles[profile].append(row)

    print("\n2. Does paperless billing raise churn risk in high-risk demographics?")
    print(f"  Overall churn was {overall:.1%}. High-risk profiles had above-average")
    print("  churn and at least 100 customers, grouped by senior status, partner")
    print("  and dependents. Each customer belongs to one profile.")
    for (senior, partner, dependents), group in sorted(profiles.items()):
        rate = churn_rate(group)
        if len(group) < 100 or rate <= overall:
            continue
        label = ", ".join((
            "Seniors" if senior else "Non-seniors",
            "with partner" if partner == "Yes" else "no partner",
            "with dependents" if dependents == "Yes" else "no dependents",
        ))
        paperless = [row for row in group if row["paperlessBilling"] == "Yes"]
        paper = [row for row in group if row["paperlessBilling"] == "No"]
        gap, matched = billing_comparison(group)
        print(f"  {label} ({rate:.1%} churn, {len(group):,} customers)")
        print(f"    Paperless {churn_rate(paperless):.1%} ({len(paperless):,} customers)")
        print(f"    Paper     {churn_rate(paper):.1%} ({len(paper):,} customers)")
        if gap is not None:
            print(f"    Adjusted paperless minus paper gap: {100 * gap:+.1f} percentage"
                  f" points ({matched:,} in comparable groups)")
    print("  Adjusted gaps compare customers in the same tenure band with the same")
    print("  contract and internet service. These records show an association.")
    print("  They cannot tell us whether switching bills to paper would reduce churn.")


if __name__ == "__main__":
    customers = list(load_customers())
    show_long_tenure(customers)
    show_billing(customers)
