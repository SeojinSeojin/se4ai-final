"""Prioritize high-bill accounts and estimate churn for an example signup."""

from collections import Counter, defaultdict
from statistics import quantiles

import ezr
from demo_telco_01_remember import MIN_GROUP_SIZE, readable, tenure_band
from demo_telco_03_remember import DATA, churn_summary


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customer, bill, contract, tenure, churn = (
        header.index(name)
        for name in ("customerID", "MonthlyCharges-", "contract", "tenure", "churn")
    )
    example = next(source)
    rows = [row for row in source if row[bill] != "?" and row[churn] in ("Yes", "No")]
    low_bill, _, high_bill = quantiles([row[bill] for row in rows], n=4)

    groups = defaultdict(Counter)
    active_accounts = defaultdict(list)
    new_customer = Counter()
    first_year = tenure_band(1)
    for row in rows:
        band = tenure_band(row[tenure])
        status = row[churn]
        if row[bill] >= high_bill and "?" not in (row[contract], band):
            group = row[contract], band
            groups[group][status] += 1
            if status == "No":
                active_accounts[group].append(row)
        if row[contract] == example[contract] and band == first_year and row[bill] < low_bill:
            new_customer[status] += 1

    print("Which high-paying customers should we contact first?")
    print(f"High-paying means the top quarter by monthly bill (about ${high_bill:,.2f} and up).")
    baseline = sum(row[churn] == "Yes" for row in rows) / len(rows)
    eligible = [group for group, counts in groups.items()
                if counts.total() >= MIN_GROUP_SIZE and active_accounts[group]]
    if eligible:
        group = max(eligible, key=lambda key: groups[key]["Yes"] / groups[key].total())
        counts = groups[group]
        term, band = group
        print(f"The highest observed churn among high-paying groups with at least "
              f"{MIN_GROUP_SIZE} records was on {readable(term).lower()} contracts "
              f"in the {band.lower()} of service.")
        print(f"  {churn_summary(counts['Yes'], counts.total())}, "
              f"versus {baseline:.1%} across all comparison customers.")
        print("  Start with these five highest-billed accounts that stayed in the snapshot.")
        for row in sorted(active_accounts[group], key=lambda r: (-r[bill], r[customer]))[:5]:
            print(f"  {row[customer]} pays ${row[bill]:,.2f} per month.")
    else:
        print("No high-paying group had enough records and accounts to prioritize.")

    print("\nHow likely is a new customer to leave in the next year?")
    print(f"Example signup using {example[customer]}'s plan, "
          f"with a {readable(example[contract]).lower()} contract "
          f"and a ${example[bill]:,.2f} monthly bill.")
    print(f"  Among customers on that contract who paid under ${low_bill:,.2f} "
          f"and had up to 12 months of service, "
          f"{churn_summary(new_customer['Yes'], new_customer.total())}.")
    print("Use that share as a rough risk estimate. The snapshot has no full year "
          "of follow-up for each signup, so the actual 12-month probability is unknown.")


if __name__ == "__main__":
    main()
