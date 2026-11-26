"""Identify high-bill retention priorities and estimate first-year churn."""

import csv

from demo_marketing_01_remember import number
from demo_marketing_02_guess import similar_customers
from demo_telco_01_remember import DATA, MISSING, label
from demo_telco_03_remember import churn_rates, show_rate


BILL = "MonthlyCharges-"


def monthly_bill(row):
    value = row[BILL].strip()
    return None if value in MISSING else float(value)


def retention_priorities(customers):
    print("Which customers pay the most and are most at risk of leaving?")
    billed = [(monthly_bill(row), row) for row in customers]
    billed = sorted(((bill, row) for bill, row in billed if bill is not None),
                    key=lambda item: (-item[0], item[1]["customerID"]))
    cutoff = billed[(len(billed) - 1) // 4][0]
    high_bills = [row for bill, row in billed if bill >= cutoff]
    rates = churn_rates(high_bills, "contract")
    print(f"Among the top quarter by monthly bill (${cutoff:,.2f} and up, including ties), "
          "here is the share who left by contract type.")
    ranked = sorted(rates, key=rates.get, reverse=True)
    for contract in ranked:
        show_rate(f"{label(contract).capitalize()} contract", rates[contract])

    highest_risk = ranked[0]
    print(f"For a limited outreach budget, start with high-bill customers on "
          f"{label(highest_risk).lower()} contracts, the group with the highest recorded churn.")
    examples = [(bill, row) for bill, row in billed
                if bill >= cutoff and row["contract"] == highest_risk and row["churn"] == "No"]
    print("Five highest bills among customers in this group who stayed in the snapshot")
    for bill, row in examples[:5]:
        print(f"- {row['customerID']} — ${bill:,.2f}/month.")


def new_customer_guess(example, history):
    print("\nHow likely is a new customer to leave in the next year?")
    bill = monthly_bill(example)
    print(f"Using {example['customerID']} as the example new customer. "
          f"They have {label(example['internetService'])} internet on a "
          f"{label(example['contract']).lower()} contract at ${bill:,.2f}/month.")
    candidates = []
    for row in history:
        if (row["churn"] not in {"Yes", "No"} or row["contract"] != example["contract"]
                or row["internetService"] != example["internetService"]):
            continue
        months = number(row, "tenure")
        peer_bill = monthly_bill(row)
        if months is None or peer_bill is None or (months < 12 and row["churn"] == "No"):
            continue
        candidates.append({BILL: peer_bill, "left_first_year": row["churn"] == "Yes" and months <= 12})

    peers = similar_customers({BILL: bill}, candidates, (BILL,), ("left_first_year",))
    if peers:
        left = sum(row["left_first_year"] for row in peers)
        print(f"Rough first-year estimate — about {left / len(peers):.0%}. "
              f"{left} of {len(peers)} customers with the same contract and internet service "
              "and the closest monthly bills were recorded as leaving within 12 months.")
    else:
        print("There were no comparable customers with a usable first-year outcome.")
    print("This is a snapshot estimate. Customers still active before month 12 were excluded "
          "because their first-year outcome was unknown. That can skew the estimate.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = list(csv.DictReader(source))
    retention_priorities([row for row in customers if row["churn"] in {"Yes", "No"}])
    new_customer_guess(customers[0], customers[1:])


if __name__ == "__main__":
    main()
