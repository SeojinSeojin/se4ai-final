"""Find high-bill retention prospects and estimate churn for an example signup."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_telco_01_remember import DATA, read_customers, readable, tenure_band
from demo_telco_03_remember import churn_summary, observed_rate


BILL = "MonthlyCharges-"
MIN_GROUP = 30
NEW_CUSTOMER = {
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "tenure": "0",
    BILL: 95.0,
}


def profile(row):
    return row["contract"], row["internetService"], tenure_band(row["tenure"])


def main():
    customers = [row for _, row in read_customers(DATA)]
    bills = [row[BILL] for row in customers if row[BILL] is not None]
    cutoff = quantiles(bills, n=4, method="inclusive")[2] if len(bills) > 1 else min(bills, default=0)
    history = defaultdict(Counter)
    prospects = []
    for row in customers:
        bill = row[BILL]
        group = profile(row)
        if bill is None or None in group:
            continue
        high_bill = bill >= cutoff
        if row["churn"] in ("Yes", "No"):
            history[high_bill, group][row["churn"]] += 1
        if high_bill and row["churn"] == "No":
            prospects.append(row)

    print("1. Which high-paying customers should we contact first?")
    if bills:
        print(f"   Focus on the top quarter of monthly bills (${cutoff:,.2f}/month and up).")
    print("   Among customers recorded as staying, contact those in the highest-churn")
    print("   groups first. Groups share a contract, internet service and tenure band.")
    print(f"   Each group needs at least {MIN_GROUP} known outcomes. Larger bills break ties.")
    ranked = []
    for row in prospects:
        counts = history[True, profile(row)]
        if counts.total() >= MIN_GROUP:
            ranked.append((observed_rate(counts), row[BILL], row["customerID"], counts))
    for _, bill, customer_id, counts in sorted(ranked, key=lambda item: item[:3], reverse=True)[:10]:
        print(f"   {customer_id} | ${bill:,.2f}/month | Similar customers: {churn_summary(counts)}")
    if not ranked:
        print("   No customers met the shortlist criteria.")

    print("\n2. What is the new customer's chance of leaving within a year?")
    contract, internet, tenure = profile(NEW_CUSTOMER)
    bill = NEW_CUSTOMER[BILL]
    print(f"   Example signup: {readable(contract).lower()} contract, {readable(internet).lower()} "
          f"internet, just joined, ${bill:,.2f}/month.")
    matches = history[bill >= cutoff, (contract, internet, tenure)]
    if matches.total() >= MIN_GROUP:
        print(f"   Among comparable customers in the snapshot, {churn_summary(matches)}.")
    else:
        print("   There are too few comparable customers for a churn estimate.")
    print("   A 12-month probability requires a year of follow-up after signup.")
    print("   This snapshot only records whether each customer left.")


if __name__ == "__main__":
    main()
