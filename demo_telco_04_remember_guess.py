"""Prioritize retention outreach and estimate churn from comparable accounts."""

from collections import Counter, defaultdict
from statistics import quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, tenure_band


CHARGE = "MonthlyCharges-"
MIN_GROUP = 30


def profile(row):
    if row["contract"] is None or row["tenure"] is None:
        return None
    return row["contract"].replace("_", " "), tenure_band(row["tenure"])


def print_outreach(history):
    print("Which high-paying customers should John contact first?")
    bills = [row[CHARGE] for row in history if row[CHARGE] is not None]
    if len(bills) < 2:
        print("Too few monthly bills are available to build a shortlist.")
        return

    cutoff = quantiles(bills, method="inclusive")[2]
    groups = defaultdict(Counter)
    candidates = []
    for row in history:
        group = profile(row)
        if group is None or row[CHARGE] is None or row[CHARGE] < cutoff:
            continue
        groups[group][row["churn"]] += 1
        if row["churn"] == "No":
            candidates.append((row, group))

    print(f"Start with customers marked as staying whose monthly bill is at least "
          f"${cutoff:,.2f}, the cutoff for the highest quarter of bills.")
    print(f"Rank by how often high-paying customers on the same contract and in the "
          f"same tenure band left, then by monthly bill. Each group needs at least "
          f"{MIN_GROUP} records.")

    ranked = []
    for row, group in candidates:
        counts = groups[group]
        # Leave the account's own outcome out of its risk estimate.
        total = sum(counts.values()) - 1
        if total >= MIN_GROUP:
            ranked.append((counts["Yes"] / total, row[CHARGE], row["customerID"],
                           group, counts["Yes"], total))

    if not ranked:
        print("No accounts met these outreach criteria.")
    for rate, bill, account, (contract, tenure), left, total in sorted(
        ranked, key=lambda item: (-item[0], -item[1], item[2])
    )[:10]:
        print(f"- {account} — ${bill:,.2f}/month, {contract}, {tenure} with us. "
              f"{rate:.1%} of comparable accounts left ({left:,} of {total:,}).")


def print_new_customer(example, history):
    print("\nHow likely is a new customer to leave in the next year?")
    print("The file gives no follow-up period for churn, so a 12-month probability "
          "cannot be estimated from it.")
    group = profile(example)
    internet = example["internetService"]
    if group is None or internet is None:
        print("The example is missing details needed to find comparable customers.")
        return
    contract, tenure = group
    print(f"Since no new profile was supplied, use the first data row as an example "
          f"({contract}, {tenure} with us, {internet.replace('_', ' ')} internet service).")
    outcomes = Counter(
        row["churn"] for row in history
        if profile(row) == group and row["internetService"] == internet
    )
    total = sum(outcomes.values())
    if total:
        left = outcomes["Yes"]
        baseline = sum(row["churn"] == "Yes" for row in history) / len(history)
        print(f"In the available records, {left / total:.1%} of comparable customers "
              f"left ({left:,} of {total:,}), compared with {baseline:.1%} overall.")
    else:
        print("There are no comparable accounts in the available records.")


def main():
    example, *rows = read_moot(DATA)
    history = [row for row in rows if row["churn"] in ("Yes", "No")]
    print_outreach(history)
    print_new_customer(example, history)


if __name__ == "__main__":
    main()
