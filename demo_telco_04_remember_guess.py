"""Prioritize high-bill accounts and estimate churn for an example signup."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_telco_01_remember import DATA, group_value, load_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_03_remember import churn_summary


MIN_GROUP_SIZE = 30
EXAMPLE_BILL = 85.0


def profile(customer):
    return (
        customer["contract"],
        group_value(customer, "tenure"),
        customer["internetService"],
    )


def show_priority(customers):
    print("1. Which high-paying customers should we contact first?")
    cutoff = quantiles([customer[MONTHLY] for customer in customers], n=4,
                       method="inclusive")[2]
    high_bills = [customer for customer in customers if customer[MONTHLY] >= cutoff]
    groups = defaultdict(Counter)
    for customer in high_bills:
        key = profile(customer)
        if None not in key:
            groups[key][customer["churn"]] += 1

    rates = {
        key: counts["Yes"] / sum(counts.values())
        for key, counts in groups.items()
        if sum(counts.values()) >= MIN_GROUP_SIZE
    }
    candidates = [customer for customer in high_bills
                  if customer["churn"] == "No" and profile(customer) in rates]
    candidates.sort(key=lambda customer: (
        -rates[profile(customer)], -customer[MONTHLY], customer["customerID"],
    ))

    print(f"Start with the highest quarter of monthly bills (USD {cutoff:,.2f} and up).")
    print("Rank accounts recorded as staying by churn among high-bill customers "
          "with the same contract, tenure band, and internet service "
          f"(at least {MIN_GROUP_SIZE} records per group). Higher bills break risk ties.")
    print(f"  All high-bill customers | {churn_summary(Counter(c['churn'] for c in high_bills))}")
    if not candidates:
        print("  No accounts met the shortlist criteria.")
    for customer in candidates[:10]:
        contract, tenure, internet = profile(customer)
        print(f"  {customer['customerID']} | USD {customer[MONTHLY]:,.2f}/month | "
              f"{contract.replace('_', ' ')}, {tenure}, {internet.replace('_', ' ')} | "
              f"{churn_summary(groups[profile(customer)])} in this group")


def show_new_customer(customers):
    print("\n2. How likely is a new customer to leave in the next year?")
    print(f"Example signup: month-to-month contract, fiber internet, "
          f"USD {EXAMPLE_BILL:,.2f} per month.")
    similar = Counter(
        customer["churn"] for customer in customers
        if customer["contract"] == "Month_to_month"
        and customer["internetService"] == "Fiber_optic"
        and customer["tenure"] is not None
        and int(customer["tenure"]) <= 3
        and abs(customer[MONTHLY] - EXAMPLE_BILL) <= 10
    )
    print("Among customers on that plan with up to three months of tenure "
          "and bills within $10 of the example:")
    print(f"  Recorded churn | {churn_summary(similar)}")
    print("The CSV gives a churn status and tenure at the time of recording. "
          "A next-year probability requires following new signups for 12 months, "
          "so use the comparison as an early risk signal.")


def main():
    customers = [customer for customer in load_customers(DATA)
                 if customer["churn"] in {"Yes", "No"} and customer[MONTHLY] is not None]
    show_priority(customers)
    show_new_customer(customers)


if __name__ == "__main__":
    main()
