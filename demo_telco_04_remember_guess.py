"""Prioritize high-paying accounts and estimate churn for an example signup."""

from statistics import quantiles

from demo_marketing_02_guess import similar_customers
from demo_telco_01_remember import DATA, display, load_customers
from demo_telco_03_remember import churn_by, print_rate


BILL = "MonthlyCharges-"


def print_retention_targets(customers):
    print("Which high-paying customers are most at risk of leaving?")
    billed = [row for row in customers if row[BILL] is not None]
    if not billed:
        print("No monthly bills are recorded.")
        return

    bills = [row[BILL] for row in billed]
    cutoff = quantiles(bills, method="inclusive")[2] if len(bills) > 1 else bills[0]
    high_bills = [row for row in billed if row[BILL] >= cutoff]
    rates = churn_by(high_bills, "contract")
    print(f"High-paying means a monthly bill of at least ${cutoff:,.2f}, "
          "the top quarter including ties.")
    if not rates:
        print("No contract types are recorded for this group.")
        return

    ranked = sorted(rates, key=lambda group: rates[group][0] / rates[group][1], reverse=True)
    for group in ranked:
        print_rate(f"{display(group)} contracts", rates[group])

    active = [
        row for row in high_bills
        if row["churn"] == "No" and row["contract"] in rates
    ]

    def priority(row):
        left, total = rates[row["contract"]]
        return left / total, row[BILL]

    print("Start with these active accounts, ordered by their contract group's "
          "departure rate, then by monthly bill.")
    for row in sorted(active, key=priority, reverse=True)[:5]:
        print(f"  {row['customerID']} — ${row[BILL]:,.2f}/month — {display(row['contract'])}")
    if not active:
        print("  No active accounts qualify.")


def print_new_customer_guess(example, history):
    print("\nHow likely is a new customer to leave in the next year?")
    print("The snapshot has no 12-month follow-up. The observed departure share "
          "among similar first-year accounts is a rough proxy for annual risk.")
    if example is None:
        print("No first-month example with a recorded bill, contract and internet service is available.")
        return

    print(f"No new profile was supplied. Using {example['customerID']} as an example "
          f"with a ${example[BILL]:,.2f} monthly bill, a "
          f"{display(example['contract'])} contract and {display(example['internetService'])} internet service.")
    peers = [
        row for row in history
        if row["customerID"] != example["customerID"]
        and row["tenure"] is not None and 0 <= int(row["tenure"]) <= 12
        and row["contract"] == example["contract"]
        and row["internetService"] == example["internetService"]
        and row[BILL] is not None
    ]
    neighbors = similar_customers(example, peers, (BILL,), ("churn",))
    if neighbors:
        left = sum(row["churn"] == "Yes" for row in neighbors)
        print_rate("Rough risk estimate for this profile", (left, len(neighbors)))
        print("The comparison uses first-year accounts with the same contract and "
              "internet service and the closest monthly bills.")
    else:
        print("Comparable accounts are too scarce to estimate risk for this profile.")


def main():
    customers = [row for _, row in load_customers(DATA) if row["churn"] in ("Yes", "No")]
    example = next((
        row for row in customers
        if row["tenure"] in ("0", "1")
        and all(row[field] is not None for field in (BILL, "contract", "internetService"))
    ), None)
    print_retention_targets(customers)
    print_new_customer_guess(example, customers)


if __name__ == "__main__":
    main()
