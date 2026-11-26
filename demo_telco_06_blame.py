"""Describe churn patterns in the local telecom customer snapshot."""

import csv
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROFILE = (
    ("contract", "Month_to_month", "Month-to-month contract"),
    ("internetService", "Fiber_optic", "Fiber internet"),
    ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ("onlineSecurity", "No", "Has internet but no online security"),
    ("techSupport", "No", "Has internet but no tech support"),
    ("paperlessBilling", "Yes", "Uses paperless billing"),
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = next(reader)
        customers = []
        for values in reader:
            customer = {}
            for header, value in zip(headers, values):
                if header.endswith("X") or value.strip() in ("", "?"):
                    continue
                # The file labels tenure as symbolic, but its values are months.
                numeric = header[0].isupper() or header == "tenure"
                customer[header.rstrip("+-")] = float(value) if numeric else value
            if customer.get("churn") in ("Yes", "No"):
                customers.append(customer)
    return customers


def churn_rate(customers):
    return sum(customer["churn"] == "Yes" for customer in customers) / len(customers)


def share(customers, field, value):
    observed = [customer[field] for customer in customers if field in customer]
    if not observed:
        return "n/a"
    return f"{observed.count(value) / len(observed):.1%}"


def describe_long_tenure(customers):
    leavers, peers, longer_stayers = [], [], []
    for customer in customers:
        tenure = customer.get("tenure")
        if tenure is None:
            continue
        if 36 <= tenure < 60:
            cohort = leavers if customer["churn"] == "Yes" else peers
            cohort.append(customer)
        elif tenure >= 60 and customer["churn"] == "No":
            longer_stayers.append(customer)

    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(leavers):,} leavers at 36–59 months with "
          f"{len(longer_stayers):,} customers still active at 60+ months.")
    print(f"Also included {len(peers):,} active customers at 36–59 months "
          "to check whether the differences show up at similar tenure.")
    print(f"{'Customer characteristic':39} {'Left 36–59':>12} "
          f"{'Active 60+':>12} {'Active 36–59':>13}")
    for field, value, label in PROFILE:
        percentages = [share(group, field, value) for group in (leavers, longer_stayers, peers)]
        print(f"{label:39} {percentages[0]:>12} {percentages[1]:>12} {percentages[2]:>13}")
    print("Month-to-month contracts stand out even against active customers at similar "
          "tenure. For a low-cost retention pilot, start with long-tenured monthly "
          "customers and test a plan or support check-in.")


def billing_comparison(customers):
    billing = defaultdict(list)
    blocks = defaultdict(lambda: defaultdict(Counter))
    for customer in customers:
        mode = customer.get("paperlessBilling")
        if mode not in ("Yes", "No"):
            continue
        billing[mode].append(customer)
        tenure = customer.get("tenure")
        if tenure is not None and all(field in customer for field in ("contract", "internetService")):
            tenure_band = sum(tenure >= cutoff for cutoff in (12, 36, 60))
            key = (tenure_band, customer["contract"], customer["internetService"])
            blocks[key][mode][customer["churn"]] += 1

    weighted_gap = weight_total = covered = 0
    for block in blocks.values():
        yes, no = block["Yes"], block["No"]
        n_yes, n_no = sum(yes.values()), sum(no.values())
        if n_yes and n_no:
            # Give greatest weight to groups with many customers in both modes.
            weight = n_yes * n_no / (n_yes + n_no)
            weighted_gap += weight * (yes["Yes"] / n_yes - no["Yes"] / n_no)
            weight_total += weight
            covered += n_yes + n_no

    for mode, label in (("Yes", "Paperless"), ("No", "Paper")):
        group = billing[mode]
        rate = f"{churn_rate(group):.1%}" if group else "n/a"
        print(f"  {label} {rate} churn ({len(group):,} customers)")
    if weight_total:
        print(f"  Like-for-like gap {100 * weighted_gap / weight_total:+.1f} percentage points "
              f"({covered:,} customers in groups with both billing options)")
    else:
        print("  No like-for-like comparison available.")


def describe_billing(customers):
    demographics = defaultdict(list)
    for customer in customers:
        key = customer.get("SeniorCitizen"), customer.get("dependents")
        if key[0] in (0, 1) and key[1] in ("Yes", "No"):
            demographics[key].append(customer)

    overall = churn_rate(customers)
    print("\n2. Is paperless billing linked to churn among higher-risk customers?")
    print(f"Overall churn was {overall:.1%}. Higher-risk groups are combinations of "
          "senior status and dependents with churn above that rate in this data.")
    print("The like-for-like gap compares billing options within the same contract type, "
          "internet service and tenure band (under 12, 12–35, 36–59 or 60+ months).")
    for (senior, dependents), group in sorted(
        demographics.items(), key=lambda item: churn_rate(item[1]), reverse=True
    ):
        rate = churn_rate(group)
        if rate > overall:
            age = "Seniors" if senior else "Non-seniors"
            household = "with dependents" if dependents == "Yes" else "without dependents"
            print(f"\n{age} {household} ({rate:.1%} churn overall)")
            billing_comparison(group)
    print("\nThese records show an association. They cannot tell us whether switching a "
          "customer to paper billing would reduce churn.")


def main():
    customers = load_customers()
    describe_long_tenure(customers)
    describe_billing(customers)


if __name__ == "__main__":
    main()
