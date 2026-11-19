"""Compare three outreach rules at the same contact budget."""

from random import Random
from statistics import median

from demo_marketing_01_remember import purchase_count, read_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, estimate
from demo_marketing_04_flow import PANEL_SIZE, TENURE, observed_outcomes
from demo_marketing_06_justify import CONTACT_LIMIT


OUTCOME = "replied_bought_and_established"
BASELINE_FIELDS = ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL")


def spending_and_acceptances(panel):
    """Give spending and earlier acceptances equal weight in rank points."""
    ranks = []
    for field in BASELINE_FIELDS[1:]:
        ordered = sorted(row[field] for row in panel)
        ranks.append({value: index for index, value in reversed(list(enumerate(ordered)))})
    return lambda row: sum(rank[row[field]] for rank, field in zip(ranks, BASELINE_FIELDS[1:]))


def verdict(advice, baseline, measure):
    if advice == baseline:
        return f"The two rules tied on {measure}."
    direction = "more" if advice > baseline else "fewer"
    return f"The advice found {abs(advice - baseline)} {direction} {measure}."


def main():
    unique = {}
    for row in observed_outcomes(read_customers()):
        if all(row[field] is not None for field in BASELINE_FIELDS):
            profile = tuple((key, value) for key, value in row.items() if key != RESPONSE)
            unique.setdefault(profile, row)

    rows = list(unique.values())
    Random(42).shuffle(rows)
    # Use complete, equally sized test groups and keep the rest for learning.
    panel_count = len(rows) // (4 * PANEL_SIZE)
    if not panel_count:
        print("There are too few complete customer records to compare the outreach rules.")
        return
    test_size = panel_count * PANEL_SIZE
    test, training = rows[:test_size], rows[test_size:]
    purchases = median(map(purchase_count, training))
    tenure = median(row[TENURE] for row in training)

    def qualifies(row):
        return row[RESPONSE] == 1 and purchase_count(row) >= purchases and row[TENURE] >= tenure

    history = [dict(row, **{OUTCOME: int(qualifies(row))}) for row in training]
    selected = {"Similar customers": [], "Highest income": [], "Spending and past yeses": []}
    for start in range(0, test_size, PANEL_SIZE):
        panel = test[start:start + PANEL_SIZE]
        for name, score in (
            ("Similar customers", lambda row: estimate(history, row, OUTREACH, OUTCOME)),
            ("Highest income", lambda row: row["INCOME"]),
            ("Spending and past yeses", spending_and_acceptances(panel)),
        ):
            selected[name].extend(sorted(panel, key=score, reverse=True)[:CONTACT_LIMIT])

    contacts = CONTACT_LIMIT * panel_count
    replies = {name: sum(row[RESPONSE] == 1 for row in group) for name, group in selected.items()}
    joint = {name: sum(map(qualifies, group)) for name, group in selected.items()}

    print(f"Historical check on {panel_count} groups of {PANEL_SIZE} customers kept separate "
          f"from training. Each rule gets {CONTACT_LIMIT} contacts per group ({contacts} total).")
    print(f"Our advice ranks customers by how often similar customers replied, made at least "
          f"{purchases:g} purchases, and had been customers for at least {tenure:g} days.")
    print("The purchase and tenure cutoffs are training-set medians. The current rule gives "
          "equal weight to spending rank and past campaign acceptance rank.")

    print(f"\n{'Contact rule':<25} {'Replied':>10} {'Met all three':>15}")
    for name in selected:
        print(f"{name:<25} {replies[name]:>4}/{contacts:<5} {joint[name]:>9}/{contacts}")

    print("\n1. Is the advice better than contacting the richest customers?")
    print(verdict(joint["Similar customers"], joint["Highest income"], "customers meeting all three goals"))
    print(verdict(replies["Similar customers"], replies["Highest income"], "responders"))

    print("\n2. Does it find more responders than using spending and past yeses?")
    print(verdict(replies["Similar customers"], replies["Spending and past yeses"], "responders"))
    print("\nRecorded time as a customer is a stand-in for staying. These historical results "
          "show who replied and shopped, and cannot tell us how many extra sales outreach would cause.")


if __name__ == "__main__":
    main()
