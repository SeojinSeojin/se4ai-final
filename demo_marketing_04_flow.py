"""Replay historical sign-ups and monitor changes to coupon recommendations."""

from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
REFERENCE_SIZE = 200
WARMUP = 200
CHECK_EVERY = 100
COUPON_SHARE = 0.20
MAX_CHANGE = 0.05
STABLE_CHECKS = 3
SIGNUP_FIELDS = {"INCOME", "AGE", "KIDHOME", "TEENHOME"}


def fit(header, history):
    table = ezr.Tbl([header, *history])
    tree = ezr.tree(table, table.rows)
    # Lower scores mean better combined outcomes. Set the cutoff using
    # historical customers so a new sign-up can be scored individually.
    scores = sorted(leaf.mu for leaf in ezr.leafs(tree) for _ in leaf.rows)
    cutoff = scores[int(len(scores) * COUPON_SHARE) - 1]

    def recommend(profile):
        return ezr.leaf(tree, profile).mu < cutoff

    return recommend


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    goals = [i for i, name in enumerate(names) if name.endswith(("+", "-"))]
    features = [
        i for i, name in enumerate(names)
        if name in SIGNUP_FIELDS or name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    columns = features + goals
    header = [names[i] for i in columns]
    customers = list(enumerate(source, start=1))
    Random(42).shuffle(customers)
    reference = [
        [row[i] for i in features] for _, row in customers[:REFERENCE_SIZE]
    ]

    print("Coupon advice for new sign-ups")
    print("This is a shuffled replay. Customer numbers identify rows in the file.")
    print("Assume income, age, household, marital status and education are available at sign-up.")
    print("We favor customers with better overall purchase, engagement, response,")
    print("complaint and tenure records among similar past customers.")
    print("Budget assumption: aim below 20% in training, skipping groups tied at the cutoff.")
    print("These records estimate who looks promising. Measuring extra sales from")
    print("the coupon would require a comparison group that receives no coupon.")
    print(f"Before training on {WARMUP} completed records, hold coupons.")
    print("The replay makes each customer's recorded outcomes available after the decision.")
    print()

    history = []
    recommend = None
    previous = None
    stable_checks = 0
    stable_at = None
    latest_check = None
    sent = 0
    stream = customers[REFERENCE_SIZE:]
    for count, (customer, row) in enumerate(stream, start=1):
        profile = [row[i] for i in features]
        send = recommend is not None and recommend(profile)
        sent += send
        decision = "Send coupon" if send else "Hold coupon"
        reason = " (collecting initial outcomes)" if recommend is None else ""
        print(f"Sign-up {count:4d} (customer {customer:4d}) — {decision}{reason}")

        if all(row[i] != "?" for i in goals):
            history.append([row[i] for i in columns])

        if len(history) < WARMUP or (count % CHECK_EVERY and count != len(stream)):
            continue

        recommend = fit(header, history)
        current = [recommend(profile) for profile in reference]
        latest_check = count
        if previous is not None:
            changed = sum(before != after for before, after in zip(previous, current))
            fraction = changed / len(reference)
            if fraction <= MAX_CHANGE:
                stable_checks += 1
                if stable_checks == STABLE_CHECKS:
                    stable_at = count
            else:
                stable_checks = 0
                stable_at = None
            print(f"  After {count:,} sign-ups, advice changed for "
                  f"{changed}/{len(reference)} comparison customers ({fraction:.1%}).")
        previous = current

    print(f"\nRecommended coupons for {sent:,} of {len(stream):,} replayed sign-ups.")
    print(f"Stability means at most {MAX_CHANGE:.0%} of the same {len(reference)} "
          f"comparison customers change advice at each of {STABLE_CHECKS} checks in a row.")
    if stable_at is None:
        print(f"Keep collecting sign-ups. By the last check at {latest_check:,}, "
              "the advice had yet to meet that stability target or stay there.")
    else:
        print(f"The advice met that stability target after {stable_at:,} sign-ups "
              f"and stayed within it through the last check at {latest_check:,}.")


if __name__ == "__main__":
    main()
