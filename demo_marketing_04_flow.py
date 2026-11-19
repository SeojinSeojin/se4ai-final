"""Replay historical sign-ups and monitor changes in coupon recommendations."""

from collections import deque
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {"INCOME", "KIDHOME", "TEENHOME"}
PANEL_SIZE = 250
WARMUP = 300
UPDATE_EVERY = 100
COUPON_SHARE = 0.20
STABILITY_SHARE = 0.95
STABILITY_UPDATES = 3
MIN_LEAF = 40


def load_customers():
    rows = ezr.csv(str(DATA))
    source_header = next(rows)
    # Keep goal columns and only predictors assumed to be available at sign-up.
    indices = [
        i for i, name in enumerate(source_header)
        if name in SIGNUP_FIELDS or name.endswith(("+", "-"))
    ]
    header = [source_header[i] for i in indices]
    customers = [
        (i, [row[j] for j in indices])
        for i, row in enumerate(rows, start=1)
    ]
    Random(ezr.the.Seed).shuffle(customers)
    return header, customers


class CouponPolicy:
    def __init__(self, training):
        self.score = ezr.ranker(training)
        scores = sorted(map(self.score, training.rows))
        # A leaf can span the cutoff. Skip that entire tied group.
        self.cutoff = scores[int(len(scores) * COUPON_SHARE)]

    def send(self, signup):
        return self.score(signup) < self.cutoff


def signup_only(row, goal_indices):
    return ["?" if i in goal_indices else value for i, value in enumerate(row)]


def replay():
    header, customers = load_customers()
    training = ezr.Tbl([header])
    goal_indices = {goal.at for goal in training.y}
    panel = [
        signup_only(row, goal_indices) for _, row in customers[:PANEL_SIZE]
    ]
    warmup = customers[PANEL_SIZE:PANEL_SIZE + WARMUP]
    stream = customers[PANEL_SIZE + WARMUP:]
    for _, row in warmup:
        if all(row[i] != "?" for i in goal_indices):
            ezr.addRow(training, row)

    policy = CouponPolicy(training)
    recent_decisions = deque(maxlen=STABILITY_UPDATES + 1)
    recent_decisions.append([policy.send(row) for row in panel])
    stable_since = None
    pending = []

    print("Should I send this customer a coupon?")
    print("Use the send or skip recommendation next to each sign-up below.")
    print("The model uses income and the number of children and teens at home.")
    print("It favors customers with stronger purchase, response and tenure records")
    print("among similar past customers, using all the recorded goals.")
    print("Recorded tenure is a proxy for staying. The data does not measure")
    print("whether sending a coupon causes an extra purchase or response.")
    print(f"Budget assumption: target up to {COUPON_SHARE:.0%} of past customers.")
    print("A group tied at the cutoff is skipped. The actual send rate can vary.")
    print(f"Replay uses {WARMUP} historical records to start and updates every")
    print(f"{UPDATE_EVERY} sign-ups as their outcomes become available.")
    print("The replay uses shuffled records and simulates batch outcome reporting.")
    print("Customer numbers refer to data rows, with the header excluded.")
    print()

    for seen, (customer, row) in enumerate(stream, start=1):
        signup = signup_only(row, goal_indices)
        decision = "SEND a coupon" if policy.send(signup) else "SKIP the coupon"
        print(f"Sign-up {seen:4d} | customer {customer:4d} | {decision}")

        # The replay reveals outcomes only after issuing the recommendations.
        if all(row[i] != "?" for i in goal_indices):
            pending.append(row)
        if seen % UPDATE_EVERY and seen != len(stream):
            continue

        for observed in pending:
            ezr.addRow(training, observed)
        pending.clear()
        policy = CouponPolicy(training)
        current = [policy.send(signup) for signup in panel]
        previous = recent_decisions[-1]
        changed = sum(before != after for before, after in zip(previous, current))
        recent_decisions.append(current)
        print(f"  After {seen} sign-ups, {changed} of {len(panel)} reference "
              f"recommendations changed at this update.")

        if len(recent_decisions) == recent_decisions.maxlen:
            unchanged = sum(
                all(decision == votes[0] for decision in votes)
                for votes in zip(*recent_decisions)
            )
            stable = (
                unchanged / len(panel) >= STABILITY_SHARE
                and all(any(votes) and not all(votes) for votes in recent_decisions)
            )
            if stable and stable_since is None:
                stable_since = seen
            elif not stable:
                stable_since = None

    print("\nHave we seen enough sign-ups for the advice to settle?")
    print(f"We check the same {len(panel)} reserved customers at every update.")
    print(f"Advice is considered steady when at least {STABILITY_SHARE:.0%} keep")
    print(f"the same recommendation through {STABILITY_UPDATES} updates, with")
    print("both send and skip recommendations represented at each update.")
    if stable_since is None:
        print(f"No. That rule was unmet at the end of this {seen}-sign-up replay.")
    else:
        print(f"Yes. The latest steady stretch was confirmed after {stable_since}")
        print(f"new sign-ups and held through the end of the replay ({seen}).")
    print(f"The final model recommends coupons for {sum(current)} of the")
    print(f"{len(panel)} reference customers.")


if __name__ == "__main__":
    ezr.the.Leaf = MIN_LEAF
    replay()
