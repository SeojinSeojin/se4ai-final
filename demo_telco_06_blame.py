"""Describe tenure and billing patterns in the telco churn snapshot."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [
            (name, name.rstrip("+-"), name[0].isupper())
            for name in reader.fieldnames
            if not name.endswith("X") and name != "customerID"
        ]
        for raw in reader:
            customer = {}
            for name, key, numeric in columns:
                value = raw[name].strip()
                if value in ("", "?"):
                    customer[key] = None
                else:
                    customer[key] = float(value) if numeric else value
            # The file labels tenure as symbolic, but its values count months.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            if customer["churn"] in ("Yes", "No"):
                yield customer


def churn_rate(customers):
    return sum(customer["churn"] == "Yes" for customer in customers) / len(customers)


def tenure_comparison(customers):
    left = []
    stayed = []
    longer = []
    for customer in customers:
        months = customer["tenure"]
        if months is None:
            continue
        if 36 <= months < 60:
            (left if customer["churn"] == "Yes" else stayed).append(customer)
        elif months >= 60 and customer["churn"] == "No":
            longer.append(customer)

    print("1. What separates customers who leave after several years?")
    print(f"   {len(left):,} left after 3 to under 5 years. "
          f"{len(longer):,} were still with us at 5 years or more.")
    print(f"   The {len(stayed):,} customers still with us at 3 to under 5 years "
          "provide a same-tenure comparison.")
    print(f"   {'Customer characteristic':<32} {'Left':>7} "
          f"{'Still here, 5+ yrs':>19} {'Still here, 3–<5 yrs':>21}")

    characteristics = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Internet without tech support", "techSupport", "No"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ]
    for label, field, value in characteristics:
        rates = []
        for group in (left, longer, stayed):
            known = [customer[field] for customer in group if customer[field] is not None]
            rates.append(known.count(value) / len(known))
        print(f"   {label:<32} {rates[0]:>6.1%} {rates[1]:>18.1%} {rates[2]:>20.1%}")

    print("   Month-to-month contracts stand out even at similar tenure. "
          "For a small retention pilot,")
    print("   start by calling 3-to-under-5-year customers on month-to-month contracts "
          "to ask about service issues.")


def comparable_billing_rates(customers):
    groups = defaultdict(lambda: {"Yes": [], "No": []})
    for customer in customers:
        months = customer["tenure"]
        contract = customer["contract"]
        internet = customer["internetService"]
        billing = customer["paperlessBilling"]
        if None in (months, contract, internet) or billing not in ("Yes", "No"):
            continue
        groups[months // 12, contract, internet][billing].append(customer)

    weight_total = paperless_total = paper_total = covered = 0
    for group in groups.values():
        paperless, paper = group["Yes"], group["No"]
        if paperless and paper:
            size = len(paperless) + len(paper)
            # Give the most weight to groups with substantial use of both options.
            weight = len(paperless) * len(paper) / size
            weight_total += weight
            paperless_total += weight * churn_rate(paperless)
            paper_total += weight * churn_rate(paper)
            covered += size
    if not weight_total:
        return None
    return paperless_total / weight_total, paper_total / weight_total, covered


def billing_comparison(customers):
    print("\n2. Is paperless billing linked to higher churn in high-risk groups?")
    print(f"   Overall, {churn_rate(customers):.1%} of customers in the file had left.")
    demographics = [
        ("Seniors without dependents",
         lambda c: c["SeniorCitizen"] == 1 and c["dependents"] == "No"),
        ("Non-seniors without a partner or dependents",
         lambda c: c["SeniorCitizen"] == 0 and c["partner"] == "No"
         and c["dependents"] == "No"),
    ]
    for label, belongs in demographics:
        group = [customer for customer in customers if belongs(customer)]
        paperless = [c for c in group if c["paperlessBilling"] == "Yes"]
        paper = [c for c in group if c["paperlessBilling"] == "No"]
        print(f"   {label} had {churn_rate(group):.1%} churn overall.")
        print(f"     Observed churn was {churn_rate(paperless):.1%} for paperless "
              f"({len(paperless):,} customers) and {churn_rate(paper):.1%} "
              f"for paper bills ({len(paper):,}).")
        rates = comparable_billing_rates(group)
        if rates is None:
            print("     No comparable groups used both billing options.")
            continue
        paperless_rate, paper_rate, covered = rates
        gap = 100 * (paperless_rate - paper_rate)
        print(f"     After comparing customers by years of tenure, contract and internet "
              f"type, the rates were {paperless_rate:.1%} and {paper_rate:.1%},")
        print(f"     a gap of {gap:+.1f} percentage points (paperless minus paper) "
              f"across groups covering {covered:,} of {len(group):,} customers.")
    print("   The comparisons give more weight to groups where both billing options "
          "are common.")
    print("   Paperless customers left more often in both groups, even after this "
          "comparison.")
    print("   These records cannot establish whether switching someone to paperless "
          "billing would make them more likely to leave.")


if __name__ == "__main__":
    customers = list(load_customers())
    tenure_comparison(customers)
    billing_comparison(customers)
