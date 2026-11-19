"""Compare long-tenure customers and examine churn by billing preference."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = []
        for record in csv.DictReader(source):
            customer = {}
            for name, raw_value in record.items():
                if name.endswith("X"):
                    continue
                value = raw_value.strip()
                if value in ("", "?"):
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            if customer["tenure"] is not None and customer["churn"] in ("Yes", "No"):
                # This file stores months in a lowercase (symbolic) column.
                customer["tenure"] = int(customer["tenure"])
                customers.append(customer)
    return customers


def churn_rate(customers):
    return mean(customer["churn"] == "Yes" for customer in customers)


def share(customers, field, value):
    observed = [customer[field] for customer in customers if customer[field] is not None]
    return f"{observed.count(value) / len(observed):.1%}" if observed else "n/a"


def explain_tenure(customers):
    left = [c for c in customers if 36 <= c["tenure"] < 60 and c["churn"] == "Yes"]
    stayed = [c for c in customers if c["tenure"] >= 60 and c["churn"] == "No"]
    peers = [c for c in customers if 36 <= c["tenure"] < 60 and c["churn"] == "No"]
    groups = (left, stayed, peers)

    print("1. What separates customers who leave after several years?")
    print(f"   A: Left after 36–59 months ({len(left):,} customers)")
    print(f"   B: Still customers at 60+ months ({len(stayed):,})")
    print(f"   C: Still customers at 36–59 months ({len(peers):,})")
    print(f"   {'Account detail':32} {'A':>9} {'B':>9} {'C':>9}")
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
        ("No tech support plan", "techSupport", "No"),
    ):
        values = [share(group, field, value) for group in groups]
        print(f"   {label:32} {values[0]:>9} {values[1]:>9} {values[2]:>9}")
    bills = [mean(c["MonthlyCharges-"] for c in group if c["MonthlyCharges-"] is not None)
             for group in groups]
    bill_labels = [f"${bill:.2f}" for bill in bills]
    print(f"   {'Average monthly bill':32} {bill_labels[0]:>9} {bill_labels[1]:>9} {bill_labels[2]:>9}")
    print("   Month-to-month contracts and electronic checks are more common among")
    print("   leavers, even when compared with customers in the same tenure range.")
    print("   For a low-cost retention test, start with a small outreach pilot among")
    print("   longtime month-to-month customers and measure churn against a holdout.")


def adjusted_gap(customers):
    """Standardize both billing rates to the same contract and tenure mix."""
    strata = defaultdict(lambda: defaultdict(list))
    for customer in customers:
        contract = customer["contract"]
        if contract is not None:
            tenure_band = min(customer["tenure"] // 12, 5)
            strata[contract, tenure_band][customer["paperlessBilling"]].append(customer)

    covered = 0
    weighted_gap = 0.0
    for billing in strata.values():
        paperless, paper = billing["Yes"], billing["No"]
        if min(len(paperless), len(paper)) >= 5:
            size = len(paperless) + len(paper)
            weighted_gap += size * (churn_rate(paperless) - churn_rate(paper))
            covered += size
    return (weighted_gap / covered if covered else None), covered


def explain_billing(customers):
    demographics = defaultdict(list)
    for customer in customers:
        key = tuple(customer[name] for name in ("SeniorCitizen", "partner", "dependents"))
        if None not in key and customer["paperlessBilling"] in ("Yes", "No"):
            demographics[key].append(customer)

    eligible = [key for key, group in demographics.items() if len(group) >= 100]
    highest_risk = sorted(eligible, key=lambda key: churn_rate(demographics[key]), reverse=True)[:2]

    print("\n2. Is paperless billing linked to churn in higher-risk groups?")
    print("   High risk means the two groups with the highest observed churn,")
    print("   grouping by senior status, partner and dependents (at least 100 per group).")
    for senior, partner, dependents in highest_risk:
        group = demographics[senior, partner, dependents]
        paperless = [c for c in group if c["paperlessBilling"] == "Yes"]
        paper = [c for c in group if c["paperlessBilling"] == "No"]
        senior_label = "Seniors" if senior == 1 else "Non-seniors"
        partner_label = "with a partner" if partner == "Yes" else "without a partner"
        dependents_label = "with dependents" if dependents == "Yes" else "without dependents"
        print(f"   {senior_label} {partner_label}, {dependents_label} ({churn_rate(group):.1%} overall)")
        if paperless and paper:
            gap = churn_rate(paperless) - churn_rate(paper)
            print(f"     Paperless {churn_rate(paperless):.1%} (n={len(paperless)}) vs. "
                  f"paper {churn_rate(paper):.1%} (n={len(paper)}), a {gap * 100:+.1f}-point gap.")
            adjusted, covered = adjusted_gap(group)
            if adjusted is not None:
                print(f"     With the same contract and tenure mix, the gap is "
                      f"{adjusted * 100:+.1f} points ({covered}/{len(group)} customers in comparable groups).")
        else:
            print("     Only one billing option is represented in this group.")
    print("   Paperless customers churned more often in both groups. These comparisons")
    print("   cannot establish whether switching to paper billing would improve retention.")


if __name__ == "__main__":
    customers = read_customers()
    explain_tenure(customers)
    explain_billing(customers)
