"""Prioritize retention outreach and estimate churn for an example signup."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_marketing_01_remember import load_moot
from demo_telco_01_remember import DATA, tenure_group

BILL = "MonthlyCharges-"


def peer_group(customer):
    return (
        customer.get("contract"),
        tenure_group(customer["tenure"]) if "tenure" in customer else None,
        customer.get("internetService"),
    )


def main():
    customers = [row for _, row in load_moot(DATA) if row.get("churn") in ("Yes", "No")]
    outcomes = defaultdict(Counter)
    for customer in customers:
        outcomes[peer_group(customer)][customer["churn"]] += 1

    print("Which high-paying customers are most at risk of leaving?")
    bills = [row[BILL] for row in customers if BILL in row]
    cutoff = quantiles(bills, n=4, method="inclusive")[2]
    print(f"Start with customers still on file who pay at least ${cutoff:,.2f} per month "
          "(the top quarter of recorded bills).")
    print("These 10 have the highest observed churn rates among peers with the same "
          "contract, tenure band and internet service, with at least 30 peers. Higher bills break ties.")

    ranked = []
    for customer in customers:
        if customer["churn"] != "No" or customer.get(BILL, 0) < cutoff:
            continue
        group = peer_group(customer)
        if None in group:
            continue
        counts = outcomes[group]
        left = counts["Yes"]
        peers = sum(counts.values()) - 1  # Exclude the customer being scored.
        if peers >= 30:
            ranked.append((left / peers, customer[BILL], customer["customerID"], left, peers))

    for rate, bill, customer_id, left, peers in sorted(ranked, reverse=True)[:10]:
        print(f"- {customer_id} — ${bill:,.2f}/month, {rate:.1%} peer churn "
              f"({left} of {peers} left)")

    print("\nHow likely is a new customer to leave in the next year?")
    signup = {"contract": "Month_to_month", "tenure": "0", "internetService": "Fiber_optic"}
    print("Example signup assumes a month-to-month contract and fiber internet.")
    counts = outcomes[peer_group(signup)]
    left, peers = counts["Yes"], sum(counts.values())
    print(f"Among comparable accounts with up to 12 months of tenure, "
          f"{left} of {peers} had left ({left / peers:.1%}).")
    print("Use that figure as a rough risk signal. The data gives a churn snapshot "
          "without 12 months of follow-up from signup, so it cannot establish "
          "this customer's chance of leaving in the next year.")


if __name__ == "__main__":
    main()
