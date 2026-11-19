"""Identify high-bill retention priorities and estimate churn for an example sign-up."""

from collections import defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import DATA, MIN_GROUP
from demo_telco_02_remember import TOP_CUSTOMERS
from demo_telco_03_remember import churn_rate, describe


def main():
    source = ezr.csv(str(DATA))
    columns = {name: index for index, name in enumerate(next(source))}
    # Use the first record as the example because no new profile was supplied.
    example = next(source)
    history = list(source)
    bills = [
        row[columns["MonthlyCharges-"]] for row in history
        if row[columns["MonthlyCharges-"]] != "?"
    ]
    high_bill = quantiles(bills, n=4, method="inclusive")[-1]

    def profile(row):
        contract, tenure, bill = (
            row[columns[name]] for name in ("contract", "tenure", "MonthlyCharges-")
        )
        if "?" in (contract, tenure, bill):
            return None
        band = "0–12 months" if tenure <= 12 else "13–24 months" if tenure <= 24 else "25+ months"
        return contract.replace("_", "-").capitalize(), band, bill >= high_bill

    outcomes = defaultdict(list)
    customers = defaultdict(list)
    for row in history:
        group = profile(row)
        if group is None:
            continue
        churn = row[columns["churn"]]
        if churn in ("Yes", "No"):
            outcomes[group].append(churn == "Yes")
        customers[group].append(row)

    print("Which high-paying customers are most at risk of leaving?")
    print(f"Among bills of ${high_bill:,.2f}/month and up (the top quarter), "
          f"compare groups with at least {MIN_GROUP} recorded outcomes.")
    eligible = [group for group in outcomes if group[2] and len(outcomes[group]) >= MIN_GROUP]
    if eligible:
        highest = max(eligible, key=lambda group: (churn_rate(outcomes[group]), len(outcomes[group])))
        describe(f"Highest observed churn: {highest[0]}, {highest[1]} as a customer",
                 outcomes[highest])
        print("  Highest bills in that group (historical records):")
        for row in sorted(customers[highest],
                          key=lambda row: row[columns["MonthlyCharges-"]],
                          reverse=True)[:TOP_CUSTOMERS]:
            print(f"    {row[columns['customerID']]} — ${row[columns['MonthlyCharges-']]:,.2f}/month")
        print("  For retention outreach, look for active customers with this profile.")
    else:
        print("  Too few recorded outcomes to identify a high-bill priority group.")

    print("\nHow likely is a new customer to leave in the next year?")
    print(f"  Example profile from the first data row ({example[columns['customerID']]}), "
          "held out of the comparison.")
    group = profile(example)
    comparable = outcomes.get(group, [])
    if len(comparable) >= MIN_GROUP:
        bill_band = "in the top quarter" if group[2] else "below the top quarter"
        describe(f"Similar customers on {group[0].lower()} contracts, "
                 f"{group[1]} with the provider, bills {bill_band}", comparable)
    else:
        print("  Too few comparable records to give an observed churn rate.")
    print("  The file gives churn status without a dated follow-up period. "
          "A next-year probability cannot be estimated from these records alone.")


if __name__ == "__main__":
    main()
