"""Describe churn patterns in the local telecom customer snapshot."""

import csv
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            customer = {}
            for header, value in raw.items():
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                value = value.strip()
                if value in ("", "?"):
                    customer[name] = None
                elif header[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            # The MOOT header makes tenure symbolic, but its values are month counts.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            if customer["churn"] in ("Yes", "No"):
                yield customer


def share(customers, field, value):
    known = [customer[field] for customer in customers if customer[field] is not None]
    return known.count(value), len(known)


def rate(counts):
    count, total = counts
    return count / total


def describe(counts):
    count, total = counts
    if not total:
        return "no records"
    return f"{rate(counts):.1%} ({count:,}/{total:,})"


def compare_tenure(customers):
    with_tenure = [c for c in customers if c["tenure"] is not None]
    leavers = [c for c in with_tenure if 36 <= c["tenure"] < 60 and c["churn"] == "Yes"]
    longer_stayers = [c for c in with_tenure if c["tenure"] >= 60 and c["churn"] == "No"]
    same_tenure_stayers = [
        c for c in with_tenure if 36 <= c["tenure"] < 60 and c["churn"] == "No"
    ]

    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(leavers):,} customers who left after 3 to under 5 years")
    print(f"with {len(longer_stayers):,} customers still active after 5 or more years.")
    print("Account features, ordered by the size of the gap")
    features = [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("contract", "Two_year", "Two-year contract"),
        ("paymentMethod", "Electronic_check", "Pays by electronic check"),
        ("internetService", "Fiber_optic", "Has fiber internet"),
        ("techSupport", "Yes", "Has tech support"),
        ("onlineSecurity", "Yes", "Has online security"),
        ("paperlessBilling", "Yes", "Uses paperless billing"),
    ]
    comparisons = []
    for field, value, label in features:
        left = share(leavers, field, value)
        stayed = share(longer_stayers, field, value)
        if left[1] and stayed[1]:
            comparisons.append((abs(rate(left) - rate(stayed)), label, left, stayed))
    for _, label, left, stayed in sorted(comparisons, reverse=True):
        print(f"  {label}: {describe(left)} left group vs {describe(stayed)} longer-staying group")

    left_monthly = share(leavers, "contract", "Month_to_month")
    same_monthly = share(same_tenure_stayers, "contract", "Month_to_month")
    print(f"Within the same 3-to-under-5-year window, {describe(left_monthly)} of leavers")
    print(f"and {describe(same_monthly)} of active customers were month-to-month.")
    print("For a small retention pilot, start with long-tenured month-to-month customers.")
    print("These account patterns show where to look for reasons customers leave.")


def billing_comparison(customers, label):
    paperless = share([c for c in customers if c["paperlessBilling"] == "Yes"], "churn", "Yes")
    paper = share([c for c in customers if c["paperlessBilling"] == "No"], "churn", "Yes")
    gap = ""
    if paperless[1] and paper[1]:
        gap = f", a {100 * (rate(paperless) - rate(paper)):+.1f} percentage-point gap"
    print(f"  {label}: {describe(paperless)} paperless vs {describe(paper)} paper{gap}")


def compare_billing(customers):
    high_risk = [
        c for c in customers
        if c["SeniorCitizen"] == 1 and c["partner"] == "No" and c["dependents"] == "No"
    ]
    print("\n2. Is paperless billing linked to higher churn in a high-risk group?")
    print("This comparison focuses on senior citizens with no partner or dependents.")
    print(f"Their overall churn rate was {describe(share(high_risk, 'churn', 'Yes'))},")
    print(f"compared with {describe(share(customers, 'churn', 'Yes'))} across all customers.")
    print("Churn by billing method")
    billing_comparison(high_risk, "All contracts")
    for contract, label in [
        ("Month_to_month", "Month-to-month"),
        ("One_year", "One-year contract"),
        ("Two_year", "Two-year contract"),
    ]:
        billing_comparison([c for c in high_risk if c["contract"] == contract], label)
    print("Churn was higher with paperless billing overall and among month-to-month customers.")
    print("The annual-contract groups had few departures, so their rates are less reliable.")
    print("This snapshot shows an association. Testing a billing change would be needed")
    print("to learn whether switching customers to paper bills would improve retention.")


def main():
    customers = list(load_customers())
    compare_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
