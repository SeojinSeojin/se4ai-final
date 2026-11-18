"""Find high-bill retention candidates and estimate churn for an example signup."""

from collections import defaultdict

from demo_marketing_02_guess import predict
from demo_telco_02_remember import DATA, MONTHLY, display, read_customers


def segment(row):
    return row["contract"], row["internetService"]


def print_retention_candidates(rows):
    print("1. Which high-paying customers are most at risk of leaving?")
    bills = sorted(row[MONTHLY] for row in rows if row[MONTHLY] is not None)
    if not bills:
        print("No monthly bills were recorded.")
        return

    cutoff = bills[3 * (len(bills) - 1) // 4]
    groups = defaultdict(list)
    for row in rows:
        if row[MONTHLY] is not None and row[MONTHLY] >= cutoff and all(segment(row)):
            groups[segment(row)].append(row)

    print(f"Among customers billed ${cutoff:,.2f} or more per month "
          "(the top quarter, including ties), compare groups by contract and internet service.")
    ranked = []
    for (contract, internet), members in groups.items():
        active = [row for row in members if row["churn"] == "No"]
        if len(members) >= 50 and active:
            left = len(members) - len(active)
            ranked.append((left / len(members), left, contract, internet, active))

    if not ranked:
        print("No group had 50 records and at least one customer who stayed.")
        return

    rate, left, contract, internet, active = max(ranked, key=lambda group: group[:4])
    total = left + len(active)
    service = "no internet service" if internet == "No" else f"{display(internet)} internet"
    print(f"Highest observed departure rate among groups with 50 or more records "
          f"and customers still active in the data: {display(contract)} contracts with "
          f"{service}, {rate:.1%} ({left:,} of {total:,} left).")
    print("For a small outreach list, here are the five highest bills among customers "
          "who stayed in that group. Confirm they are still active before contacting them.")
    for row in sorted(active, key=lambda row: (-row[MONTHLY], row["customerID"] or ""))[:5]:
        print(f"  {row['customerID'] or 'Unknown ID'} — ${row[MONTHLY]:,.2f}/month")


def print_signup_estimate(line, profile, history):
    print("\n2. How likely is a new customer to leave in the next year?")
    contract, internet = segment(profile)
    print(f"No new profile was supplied. The example uses CSV line {line}: "
          f"{display(contract)} contract, {display(internet)} internet, "
          f"${profile[MONTHLY]:,.2f}/month.")
    peers = [
        (number, {MONTHLY: row[MONTHLY], "left": int(row["churn"] == "Yes")})
        for number, row in history
        if row["tenure"] is not None and 0 <= int(row["tenure"]) <= 12
        and segment(row) == segment(profile) and row[MONTHLY] is not None
    ]
    if peers:
        (rate,), matched = predict(profile, peers, (MONTHLY,), ("left",))
        print(f"Churn benchmark: {rate:.0%} ({round(rate * matched)} of {matched} left) "
              "among customers in their first 12 months with the same contract and "
              "internet service and the closest monthly bills.")
    else:
        print("No comparable first-year customers were recorded.")
    print("The CSV has no 12-month follow-up for each signup, so a next-year "
          "probability cannot be estimated reliably from this snapshot.")


def main():
    customers = [
        (line, row) for line, row in read_customers(DATA) if row["churn"] in {"Yes", "No"}
    ]
    print_retention_candidates([row for _, row in customers])
    line, profile = next(
        (line, row) for line, row in customers
        if row["tenure"] == "1" and row["churn"] == "No"
        and row[MONTHLY] is not None and all(segment(row))
    )
    print_signup_estimate(line, profile, [(number, row) for number, row in customers
                                          if number != line])


if __name__ == "__main__":
    main()
