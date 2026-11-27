"""Identify high-bill retention priorities and illustrate a new-customer estimate."""

from collections import Counter
from statistics import quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, tenure_group


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    billed = [row for row in customers if row["MonthlyCharges"] is not None]
    cutoff = quantiles([row["MonthlyCharges"] for row in billed], method="inclusive")[2]
    high_bills = [row for row in billed if row["MonthlyCharges"] >= cutoff]
    outcomes = Counter((row["contract"], row["churn"]) for row in high_bills)

    def contract_rate(contract):
        left = outcomes[contract, "Yes"]
        return left / (left + outcomes[contract, "No"])

    print("Which high-paying customers should get the first retention calls?")
    print(f"Focus on bills of ${cutoff:,.2f} per month or more, roughly the top quarter.")
    print("Share who left among these high-bill customers, by contract:")
    for contract in sorted({row["contract"] for row in high_bills},
                           key=contract_rate, reverse=True):
        left = outcomes[contract, "Yes"]
        total = left + outcomes[contract, "No"]
        print(f"  {contract.replace('_', '-')} | {contract_rate(contract):.1%} "
              f"({left:,} of {total:,} left)")

    active = [row for row in high_bills if row["churn"] == "No"]
    ranked = sorted(active, key=lambda row: (
        -contract_rate(row["contract"]), -row["MonthlyCharges"], row["customerID"]
    ))
    print("Start with these 10 accounts marked as staying in the snapshot.")
    print("Ranked by their contract group's churn rate, then by monthly bill.")
    for row in ranked[:10]:
        contract = row["contract"]
        print(f"  {row['customerID']} | ${row['MonthlyCharges']:,.2f}/month | "
              f"{contract.replace('_', '-')} | {contract_rate(contract):.1%} group churn")

    print("\nHow likely is a new customer to leave in the next year?")
    print("Example signup, since no profile was supplied: month-to-month contract.")
    peers = [
        row for row in customers
        if row["contract"] == "Month_to_month" and row["tenure"] is not None
        and tenure_group(int(row["tenure"])) == "First 12 months"
    ]
    left = sum(row["churn"] == "Yes" for row in peers)
    print(f"In the snapshot, {left:,} of {len(peers):,} month-to-month customers "
          f"in their first 12 months had left ({left / len(peers):.1%}).")
    print("That rate is a rough risk signal. The data lack 12 months of follow-up "
          "from signup, so a next-year probability is unavailable.")


if __name__ == "__main__":
    main()
