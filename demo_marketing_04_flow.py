"""Replay historical customer records to demonstrate a signup coupon policy."""

from itertools import chain
from pathlib import Path
from random import Random

import ezr


WARMUP = 500
AUDIT_SIZE = 300
DEMO_SIZE = 30
BATCH_SIZE = 100
BUDGET_SHARE = 0.20
MAX_CHANGE = 0.05
CONFIRMATIONS = 3

# Assume these fields can be collected on the signup form.
SIGNUP_FIELDS = {
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
}


def coupon_groups(outcomes, sizes):
    """Choose the highest-scoring groups within the estimated coupon budget."""
    budget = sum(sizes) * BUDGET_SHARE
    selected = set()
    scored = [group for group, outcome in enumerate(outcomes) if outcome.n]
    for group in sorted(scored, key=lambda i: ezr.mid(outcomes[i])):
        if sizes[group] > budget:
            continue
        selected.add(group)
        budget -= sizes[group]
    return selected


def changed_share(first, second):
    return sum(a != b for a, b in zip(first, second)) / len(first)


def main():
    source = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    rows = ezr.csv(str(source))
    header = next(rows)
    columns = [
        i for i, name in enumerate(header)
        if name in SIGNUP_FIELDS or name.endswith(("+", "-"))
    ]
    names = [header[i] for i in columns]
    goal_indices = [i for i, name in enumerate(names) if name.endswith(("+", "-"))]
    history = [[row[i] for i in columns] for row in rows]
    Random(42).shuffle(history)

    audit_end = WARMUP + AUDIT_SIZE
    demo_end = audit_end + DEMO_SIZE
    warmup = history[:WARMUP]
    audit = history[WARMUP:audit_end]
    demo = history[audit_end:demo_end]
    stream = history[demo_end:]

    def signup(row):
        fields = row.copy()
        for i in goal_indices:
            fields[i] = "?"
        return fields

    # Keep groups and the outcome scale fixed so changes reflect new evidence.
    # A missing outcome leaves the record eligible for advice but not training.
    baseline = ezr.Tbl(chain([names], (
        row for row in warmup if all(row[i] != "?" for i in goal_indices)
    )))
    ezr.the.Leaf = 30
    tree = ezr.tree(baseline, baseline.rows)
    leaves = ezr.leafs(tree)
    group_ids = {id(leaf): i for i, leaf in enumerate(leaves)}

    def group_for(row):
        return group_ids[id(ezr.leaf(tree, signup(row)))]

    outcomes = [ezr.Num() for _ in leaves]
    sizes = [0] * len(leaves)

    def learn(row):
        group = group_for(row)
        sizes[group] += 1
        if all(row[i] != "?" for i in goal_indices):
            ezr.add(outcomes[group], ezr.ydist(baseline, row))

    for row in warmup:
        learn(row)

    audit_groups = [group_for(row) for row in audit]
    checkpoints = []

    def record(count):
        selected = coupon_groups(outcomes, sizes)
        advice = tuple(group in selected for group in audit_groups)
        checkpoints.append((count, advice))
        return selected

    selected = record(0)
    for count, row in enumerate(stream, start=1):
        learn(row)
        if count % BATCH_SIZE == 0 or count == len(stream):
            selected = record(count)

    print("Coupon advice for Sam")
    print("Budget assumption: coupons for up to 20% of signups, based on the")
    print("customer mix seen so far. Each decision uses signup details only.")
    print("Groups are ranked by historical purchases, web visits, response,")
    print("customer tenure and complaints. Tenure is a stand-in for staying.")
    print("The records are shuffled for this replay. They show past outcomes,")
    print("so the rankings estimate customer value. Measuring the effect of a")
    print("coupon would require comparing customers with and without the offer.")
    print("\nAdvice for 30 example signups after learning from the replay")
    for number, row in enumerate(demo, start=1):
        decision = "Send a discount coupon" if group_for(row) in selected else "Skip the coupon"
        print(f"  Signup {number:2}: {decision}")

    print("\nWhen the advice settled")
    print(f"After {WARMUP} starting records, we updated the advice every {BATCH_SIZE}")
    print(f"new records and at the end, using outcomes where available. We checked")
    print(f"the same {AUDIT_SIZE} separate customers each time.")
    print("We call the advice settled when at most 5% of those decisions differ")
    print("from that checkpoint at every later check, with at least three later checks.")
    for index, (count, advice) in enumerate(checkpoints):
        later = checkpoints[index + 1:]
        if len(later) >= CONFIRMATIONS:
            largest_change = max(changed_share(advice, future) for _, future in later)
            if largest_change <= MAX_CHANGE:
                print(f"In this replay, the advice settled after {count:,} new records")
                print(f"({WARMUP + count:,} including the starting records). At most")
                print(f"{largest_change:.1%} of decisions differed at any later check.")
                break
    else:
        print(f"After {len(stream):,} new records, we still had no confirmed settling point.")
        last_change = changed_share(checkpoints[-2][1], checkpoints[-1][1])
        print(f"The last two checks differed on {last_change:.1%} of decisions.")

    print(f"The final policy would send coupons to {sum(checkpoints[-1][1])} of")
    print(f"the {AUDIT_SIZE} separate customers used to check the advice.")


if __name__ == "__main__":
    main()
