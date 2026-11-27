"""Identify high-bill retention prospects and estimate churn for an example signup."""
from collections import Counter, defaultdict

from demo_marketing_02_guess import guess
from demo_telco_01_remember import DATA, customers, tenure_band
from demo_telco_02_remember import MONTHLY


def main():
    rows = [
        row for _, row in customers(DATA)
        if row["churn"] in ("Yes", "No") and row[MONTHLY] is not None
    ]
    bills = sorted(row[MONTHLY] for row in rows)
    cutoff = bills[3 * (len(bills) - 1) // 4]
    groups = defaultdict(list)
    for row in rows:
        if row[MONTHLY] >= cutoff and row["tenure"] not in (None, "?") and row["contract"] not in (None, "?"):
            groups[row["contract"], tenure_band(int(row["tenure"]))].append(row)

    print("1. Which high-paying customers are most at risk of leaving?")
    print(f"Start with the highest-paying quarter, about ${cutoff:,.2f} per month and up.")
    print("Within that group, use the share who left among customers with the same contract and tenure range.")
    prospects = []
    for (contract, tenure), group in groups.items():
        counts = Counter(row["churn"] for row in group)
        left, total = counts["Yes"], len(group)
        for row in group:
            if row["churn"] == "No":
                prospects.append((left / total, row[MONTHLY], row["customerID"], contract, tenure, left, total))

    print("First 10 to review among customers recorded as staying, ranked by group churn rate, then bill.")
    for rate, bill, customer_id, contract, tenure, left, total in sorted(
        prospects, key=lambda item: (-item[0], -item[1], item[2])
    )[:10]:
        print(
            f"  {customer_id} | ${bill:,.2f}/month | {contract.replace('_', '-').lower()}, {tenure}"
            f" | {rate:.1%} of group left ({left:,}/{total:,})"
        )

    print("\n2. How likely is a new customer to leave in the next year?")
    signup = {MONTHLY: 95.0, "contract": "Month_to_month", "internetService": "Fiber_optic"}
    print(f"Example signup, since no profile was supplied: month-to-month fiber at ${signup[MONTHLY]:.2f}/month.")
    history = [
        {MONTHLY: row[MONTHLY], "churn": int(row["churn"] == "Yes")}
        for row in rows
        if row["contract"] == signup["contract"]
        and row["internetService"] == signup["internetService"]
        and row["tenure"] not in (None, "?")
        and tenure_band(int(row["tenure"])) == "under 12 months"
    ]
    chance, count = guess(signup, history, (MONTHLY,), "churn")
    if count:
        print(
            f"  {chance:.1%} ({round(chance * count)} of {count}) left among customers with the same"
            " contract and internet service, under 12 months of tenure, and the closest monthly bills."
        )
    else:
        print("  No comparable churn records are available for this example.")
    print("  The file lacks 12-month follow-up, so the historical share is only a rough risk indicator.")


if __name__ == "__main__":
    main()
