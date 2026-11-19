"""Identify retention priorities and estimate churn for an example signup."""

from collections import defaultdict

from demo_telco_01_remember import read_customers, readable
from demo_telco_02_remember import MONTHLY_CHARGES, TOP_CUSTOMERS
from demo_telco_03_remember import churn_by, show_rate

MIN_PEERS = 20


def peer_groups(customer):
    tenure = customer["tenure"]
    band = None if tenure is None else sum(tenure >= month for month in (6, 12, 24))
    contract = customer["contract"]
    return (contract, band, customer["internetService"]), (contract, band), ()


def main():
    customers = [c for c in read_customers() if c["churn"] in ("Yes", "No")]
    peers = defaultdict(list)
    for customer in customers:
        for group in peer_groups(customer):
            peers[group].append({"group": group, "churn": customer["churn"]})
    rates = {group: churn_by(rows, "group")[group] for group, rows in peers.items()}

    def estimate(customer, in_history=False):
        for group in peer_groups(customer):
            _, left, total = rates.get(group, (0, 0, 0))
            total -= int(in_history)
            left -= int(in_history and customer["churn"] == "Yes")
            if total >= MIN_PEERS or (not group and total > 0):
                return left / total, left, total
        return None

    print("Which high-paying customers are most at risk of leaving?")
    active = [c for c in customers if c["churn"] == "No" and c[MONTHLY_CHARGES] is not None]
    if active and len(customers) > 1:
        bills = sorted(c[MONTHLY_CHARGES] for c in active)
        cutoff = bills[3 * len(bills) // 4]
        print(f"  Among customers recorded as staying, high bills start at ${cutoff:,.2f}"
              " per month, roughly the top quarter.")
        print("  Ranked by churn among comparable customers, with higher bills first at equal risk.")
        print("  Peers share contract, tenure band and internet service where at least"
              " 20 are available. Smaller groups use broader comparisons.")
        ranked = [(estimate(c, in_history=True), c) for c in active
                  if c[MONTHLY_CHARGES] >= cutoff]
        ranked.sort(key=lambda item: (item[0][0], item[1][MONTHLY_CHARGES]), reverse=True)
        for stats, customer in ranked[:TOP_CUSTOMERS]:
            tenure = customer["tenure"]
            time_as_customer = (
                "tenure unknown" if tenure is None else f"{tenure} month(s) with us"
            )
            label = (f"{customer['customerID']} · ${customer[MONTHLY_CHARGES]:,.2f}/month"
                     f" · {readable(customer['contract'])}"
                     f" · {readable(customer['internetService'])}"
                     f" · {time_as_customer}")
            show_rate(label, stats)
    else:
        print("  There are too few records to rank high-paying customers.")

    print("\nHow likely is a new customer to leave in the next year?")
    signup = {"contract": "Month_to_month", "tenure": 0, "internetService": "Fiber_optic"}
    stats = estimate(signup)
    if stats:
        print("  Example signup assumes month-to-month fiber service.")
        show_rate("Comparable historical customers", stats)
    else:
        print("  No historical churn records are available for comparison.")
    print("  The CSV records who left but gives no follow-up dates."
          " A 12-month probability cannot be estimated from these records.")


if __name__ == "__main__":
    main()
