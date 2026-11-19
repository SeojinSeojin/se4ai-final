"""Replay coupon decisions using only information available at signup."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr


SIGNUP_FIELDS = (
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
PANEL_SIZE = 300
WARMUP_SIZE = 300
UPDATE_EVERY = 100
QUIET_CHECKS = 3
BUDGET_SHARE = 0.20


def fit(model_data, response_column):
    """Select whole customer groups in order of closeness to the goals."""
    all_goals = model_data.y
    model_data.y = [model_data.cols[response_column]]
    previous_leaf_size = ezr.the.Leaf
    ezr.the.Leaf = 60
    try:
        tree = ezr.tree(model_data, model_data.rows)
    finally:
        ezr.the.Leaf = previous_leaf_size
        model_data.y = all_goals

    selected = set()
    remaining = int(BUDGET_SHARE * len(model_data.rows))
    def priority(group):
        overall = mean(ezr.ydist(model_data, row) for row in group.rows)
        return group.mu, overall

    for group in sorted(ezr.leafs(tree), key=priority):
        if len(group.rows) <= remaining:
            selected.add(id(group))
            remaining -= len(group.rows)
    return tree, selected


def send_coupon(policy, signup):
    tree, selected = policy
    return id(ezr.leaf(tree, signup)) in selected


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    schema = ezr.Tbl([names])
    features = [names.index(name) for name in SIGNUP_FIELDS]
    goals = [col.at for col in schema.y if col.txt.endswith(("+", "-"))]
    columns = features + goals
    response = goals.index(names.index("RESPONSE+"))

    # Separate signup inputs from outcomes before any decisions are made.
    records = [([row[i] for i in features], [row[i] for i in goals])
               for row in source]
    Random(42).shuffle(records)
    panel = [signup for signup, _ in records[:PANEL_SIZE]]
    stream = records[PANEL_SIZE + WARMUP_SIZE:]
    training = ezr.Tbl([[names[i] for i in columns]])

    def learn(signup, outcomes):
        if "?" not in outcomes:
            ezr.addRow(training, signup + outcomes)

    for signup, outcomes in records[PANEL_SIZE:PANEL_SIZE + WARMUP_SIZE]:
        learn(signup, outcomes)
    policy = fit(training, len(features) + response)
    previous = [send_coupon(policy, signup) for signup in panel]
    quiet_checks = 0
    steady_at = None
    changes = 0
    responses = {True: [], False: []}

    print("Coupon advice for Sam")
    print("I assumed a budget of about 20 coupons per 100 sign-ups.")
    print("I use signup details to find groups more likely to respond."
          " When groups have the same response rate, past purchase and tenure"
          " outcomes help break the tie.")
    print("Tenure is a proxy for staying. The data cannot tell us how many"
          " extra purchases the coupon would cause.")
    print("\nIndividual decisions for the final eight sign-ups in the replay")
    for seen, (signup, outcomes) in enumerate(stream, 1):
        send = send_coupon(policy, signup)
        if seen > len(stream) - 8:
            action = "Send a coupon" if send else "Skip the coupon"
            print(f"  New signup {seen:>4}: {action}")
        if outcomes[response] != "?":
            responses[send].append(outcomes[response])
        # The replay reveals recorded outcomes only after the recommendation.
        learn(signup, outcomes)
        if seen % UPDATE_EVERY == 0:
            policy = fit(training, len(features) + response)
            current = [send_coupon(policy, signup) for signup in panel]
            changes = sum(before != after for before, after in zip(previous, current))
            if changes == 0 and any(current) and not all(current):
                quiet_checks += 1
                if quiet_checks == QUIET_CHECKS:
                    steady_at = seen
            else:
                quiet_checks = 0
                steady_at = None
            previous = current

    print(f"\nAcross {len(stream):,} replayed sign-ups, the policy recommended "
          f"{len(responses[True]):,} coupons among records with known responses.")
    for send, label in ((True, "Send"), (False, "Skip")):
        observed = responses[send]
        if observed:
            print(f"  {label} group: {mean(observed):.1%} recorded response "
                  f"({len(observed):,} customers).")

    print("\nWhen the advice settles")
    print(f"I started with {WARMUP_SIZE} historical customers and checked the "
          f"same {PANEL_SIZE} separate profiles after every {UPDATE_EVERY} new sign-ups.")
    last_check = len(stream) // UPDATE_EVERY * UPDATE_EVERY
    if steady_at is None:
        print(f"By signup {last_check:,}, the advice had yet to pass "
              f"{QUIET_CHECKS} checks in a row with zero changes.")
        if last_check:
            print(f"At the last check, {changes} of {PANEL_SIZE} test profiles "
                  "changed advice since the previous check.")
    else:
        print(f"At {steady_at:,} new sign-ups, every test profile had received "
              f"the same advice for {QUIET_CHECKS} checks in a row. "
              f"That held through the last check at {last_check:,}.")
    print("This is a shuffled historical replay. In use, outcomes would "
          "be added as they become available.")


if __name__ == "__main__":
    main()
