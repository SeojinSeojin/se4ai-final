"""Summarize observed churn for groups of comparable telecom customers."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
# Example profile because no new customer's details were provided.
NEW_CUSTOMER = {"contract": "Month_to_month", "tenure": "2", "MonthlyCharges-": 95.0}
MIN_GROUP = 30


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            customer = {}
            for name, value in row.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                if value in {"", "?"}:
                    customer[name] = None
                else:
                    customer[name] = float(value) if name[0].isupper() else value
            if customer["churn"] in {"Yes", "No"}:
                yield customer


def tenure_band(value):
    if value is None:
        return "unknown tenure"
    months = int(value)
    if months < 6:
        return "under 6 months"
    if months < 12:
        return "6–11 months"
    if months < 24:
        return "12–23 months"
    return "24 months or more"


def cohort(customer, cutoff):
    charge = customer["MonthlyCharges-"]
    if charge is None:
        bill = "unknown monthly bill"
    elif charge >= cutoff:
        bill = "top-quarter monthly bill"
    else:
        bill = "below the top quarter"
    contract = (customer["contract"] or "unknown contract").replace("_", " ").lower()
    return contract, tenure_band(customer["tenure"]), bill


def churn_count(customers):
    return sum(customer["churn"] == "Yes" for customer in customers)


def churn_rate(customers):
    return churn_count(customers) / len(customers)


def typical_bill(customers):
    return median(customer["MonthlyCharges-"] for customer in customers)


def main():
    customers = list(load_customers())
    charges = [row["MonthlyCharges-"] for row in customers
               if row["MonthlyCharges-"] is not None]
    cutoff = quantiles(charges, n=4, method="inclusive")[2]
    groups = defaultdict(list)
    for customer in customers:
        key = cohort(customer, cutoff)
        for group in (key, key[:2], key[:1]):
            groups[group].append(customer)

    baseline = churn_rate(customers)
    priorities = [
        (key, peers) for key, peers in groups.items()
        if len(key) == 3 and key[2] == "top-quarter monthly bill"
        and len(peers) >= MIN_GROUP and churn_rate(peers) > baseline
    ]
    priorities.sort(key=lambda item: (-churn_rate(item[1]), -typical_bill(item[1])))

    print("Which high-paying customers are most at risk of leaving?")
    print(f"The top quarter by monthly bill starts at ${cutoff:,.2f}. "
          f"Across all customers, {baseline:.1%} were marked as having left.")
    print(f"For retention outreach, start with these high-paying groups. "
          f"Each has at least {MIN_GROUP} customers and above-average churn.")
    for (contract, tenure, _), peers in priorities[:3]:
        print(f"  {contract.capitalize()} contract, {tenure} with us. "
              f"{churn_rate(peers):.1%} left ({churn_count(peers):,} of {len(peers):,}). "
              f"Median bill ${typical_bill(peers):,.2f} per month.")
    if not priorities:
        print("  No high-paying group met both criteria.")

    print("\nHow likely is a new customer to leave in the next year?")
    key = cohort(NEW_CUSTOMER, cutoff)
    print(f"Example profile (no customer details were supplied). {key[0].capitalize()} "
          f"contract, {NEW_CUSTOMER['tenure']} months with us, "
          f"${NEW_CUSTOMER['MonthlyCharges-']:,.2f} per month.")
    group = next((match for match in (key, key[:2], key[:1])
                  if len(groups.get(match, ())) >= MIN_GROUP), ())
    peers = groups[group] if group else customers
    comparison = ", ".join(group) or "all customers"
    print(f"In the comparison group ({comparison}), {churn_rate(peers):.1%} "
          f"were marked as having left ({churn_count(peers):,} of {len(peers):,}).")
    print("The CSV has no dated follow-up, so this comparison provides a rough "
          "retention signal. A 12-month churn probability cannot be calculated from it.")


if __name__ == "__main__":
    main()
