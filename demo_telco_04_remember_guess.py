"""Identify high-bill retention prospects and estimate churn for a sample signup."""

from collections import defaultdict
from math import ceil

from demo_marketing_01_remember import read_moot
from demo_marketing_02_guess import guess
from demo_telco_01_remember import DATA, display

BILL = "MonthlyCharges-"
OUTCOME = "left"


def peer_group(row):
    return row["contract"], row["internetService"]


def main():
    rows = [
        {**row, "tenure": int(row["tenure"]), OUTCOME: int(row["churn"] == "Yes")}
        for _, row in read_moot(DATA)
        if row["churn"] in ("Yes", "No")
        and row["tenure"] is not None and row[BILL] is not None
    ]
    sample = next(row for row in rows if row["tenure"] == 1)
    history = [row for row in rows if row is not sample]

    groups = defaultdict(list)
    for row in history:
        groups[peer_group(row)].append(row)

    by_bill = sorted(history, key=lambda row: row[BILL], reverse=True)
    cutoff = by_bill[ceil(len(by_bill) / 10) - 1][BILL]
    prospects = []
    for row in by_bill:
        if row[BILL] < cutoff:
            break
        peers = [peer for peer in groups[peer_group(row)] if peer is not row]
        rate, count = guess(row, peers, (BILL, "tenure"), OUTCOME)
        if rate is not None:
            prospects.append((rate, row[BILL], row["customerID"], count))

    print("Which high-paying customers are most at risk of leaving?")
    print(f"Start with these five accounts in the top 10% by monthly bill "
          f"(${cutoff:,.2f} or more).")
    print("Ranked by how often similar customers left, with higher bills breaking ties.")
    print("Peers share a contract and internet service type and have similar bills and tenure.")
    print("These are historical accounts to check for active status before outreach.")
    for rate, bill, customer_id, count in sorted(
        prospects, key=lambda item: (-item[0], -item[1], item[2])
    )[:5]:
        print(f"  {customer_id} | ${bill:,.2f}/month | "
              f"{rate:.0%} of {count} similar customers left")

    print("\nHow likely is a new customer to leave in the next year?")
    print("No new customer details were provided, so this example uses a held-out "
          "customer in their first month.")
    print(f"  {sample['customerID']} | {display(sample['contract'])} contract | "
          f"{display(sample['internetService'])} | ${sample[BILL]:,.2f}/month")
    peers = [row for row in groups[peer_group(sample)] if row["tenure"] <= 1]
    rate, count = guess(sample, peers, (BILL,), OUTCOME)
    if count:
        print(f"  {rate:.0%} of {count} similar first-month customers were recorded as leaving.")
    else:
        print("  There were no comparable first-month customers in the data.")
    print("The snapshot has no 12-month follow-up, so the chance of leaving "
          "within a year cannot be estimated from these records.")


if __name__ == "__main__":
    main()
