"""Replay signup decisions using historical customer outcomes."""

from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
STARTER_SIZE = 300
PANEL_SIZE = 200
UPDATE_EVERY = 100
COUPON_SHARE = 0.20
MAX_CHANGE = 0.05
REQUIRED_CHECKS = 3


def fit_policy(history):
    tree = ezr.tree(history, history.rows)

    def score(row):
        return ezr.leaf(tree, row).mu

    scores = sorted(score(row) for row in history.rows)
    # Withhold at the boundary so tied scores cannot exceed the training budget.
    cutoff = scores[int(COUPON_SHARE * len(scores))]
    return lambda row: score(row) < cutoff


def main():
    source = ezr.csv(str(DATA))
    headers = next(source)
    active = [
        i for i, name in enumerate(headers)
        if name in SIGNUP_FIELDS or name.endswith(("+", "-"))
    ]
    names = [headers[i] for i in active]
    inputs = [i for i, name in enumerate(names) if name in SIGNUP_FIELDS]
    goals = [i for i, name in enumerate(names) if name.endswith(("+", "-"))]

    def signup_profile(row):
        return [value if i in inputs else "?" for i, value in enumerate(row)]

    rows = [[row[i] for i in active] for row in source]
    Random(42).shuffle(rows)
    panel = [signup_profile(row) for row in rows[:PANEL_SIZE]]
    starter = rows[PANEL_SIZE:PANEL_SIZE + STARTER_SIZE]
    stream = rows[PANEL_SIZE + STARTER_SIZE:]

    ezr.the.Leaf = 40
    ezr.the.Cuts = 8
    history = ezr.Tbl([names])

    def learn(row):
        if all(row[i] != "?" for i in goals):
            ezr.addRow(history, row)

    for row in starter:
        learn(row)

    policy = fit_policy(history)
    previous = [policy(row) for row in panel]
    streak = 0
    confirmed_at = None
    sent = 0

    print("Coupon decisions for Sam")
    print(f"Replay with {len(history.rows)} starter records and {len(stream)} simulated sign-ups.")
    print("At signup, use age, income and household counts if available.")
    print("Prioritize customers likely to buy, engage, respond and stay, with fewer complaints.")
    print("The cutoff targets up to 20% of past customers. The signup send rate can vary.")
    print("The replay reveals historical outcomes after each decision for later updates.")
    print("In practice, update the model when those outcomes become available.")
    print("These records show customer behavior and cannot establish the coupon's effect.")
    print()

    for seen, row in enumerate(stream, 1):
        send = policy(signup_profile(row))
        sent += send
        print(f"Signup {seen:04d} | {'Send a discount coupon' if send else 'Skip the coupon'}")
        learn(row)
        if seen % UPDATE_EVERY and seen != len(stream):
            continue

        policy = fit_policy(history)
        decisions = [policy(profile) for profile in panel]
        changes = sum(old != new for old, new in zip(previous, decisions))
        print(f"  After {seen:,} sign-ups, the update changed {changes} of "
              f"{len(panel)} comparison decisions ({changes / len(panel):.1%}).")
        if changes / len(panel) <= MAX_CHANGE:
            streak += 1
            if streak == REQUIRED_CHECKS:
                confirmed_at = seen
                print(f"  Advice has stabilized by the monitoring rule at {seen:,} sign-ups.")
        else:
            if confirmed_at is not None:
                print("  Advice is changing again. Restarting the stability check.")
            streak = 0
            confirmed_at = None
        previous = decisions

    print()
    print(f"Coupon advice | Send to {sent:,} of {len(stream):,} replayed sign-ups.")
    print(f"Stability rule | At most {MAX_CHANGE:.0%} of decisions change on the same "
          f"{len(panel)} held-out profiles for {REQUIRED_CHECKS} updates in a row.")
    if confirmed_at is None:
        print(f"Stability answer | Still unconfirmed at the end of {len(stream):,} sign-ups.")
    else:
        print(f"Stability answer | Confirmed after {confirmed_at:,} new sign-ups and "
              "held through the end of this replay.")


if __name__ == "__main__":
    main()
