"""Replay historical rows as sign-ups and audit coupon decisions over time."""

from itertools import chain
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
HISTORY_SIZE = 500
AUDIT_SIZE = 200
CHECK_EVERY = 50
STABLE_CHECKS = 3
INITIAL_COUPON_SHARE = 0.20


class CouponPolicy:
    def __init__(self, history):
        self.history = history
        self.tree = ezr.tree(history, history.rows)
        self.scores = {}

        groups = ezr.leafs(self.tree)
        budget = int(len(history.rows) * INITIAL_COUPON_SHARE)
        used = 0
        for group in groups:
            self.scores[id(group)] = ezr.adds(
                ezr.ydist(history, row) for row in group.rows
            )
        groups.sort(key=lambda group: ezr.mid(self.scores[id(group)]))
        # Give whole groups the same advice. Leave room if the next group
        # would take the initial policy over the assumed coupon budget.
        for group in groups:
            if used + len(group.rows) > budget:
                self.cutoff = ezr.mid(self.scores[id(group)])
                break
            used += len(group.rows)

    def score_for(self, profile):
        return self.scores[id(ezr.leaf(self.tree, profile))]

    def send_coupon(self, profile):
        return ezr.mid(self.score_for(profile)) < self.cutoff

    def observe(self, profile, outcomes):
        if all(outcomes[col.at] != "?" for col in self.history.y):
            ezr.add(self.score_for(profile), ezr.ydist(self.history, outcomes))


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Keep only signup-time predictors and the CSV's marked outcomes.
    positions = [
        i for i, name in enumerate(header)
        if name in SIGNUP_FIELDS or name.endswith(("+", "-"))
    ]
    names = [header[i] for i in positions]
    rows = [[row[i] for i in positions] for row in source]
    Random(42).shuffle(rows)

    goal_positions = [i for i, name in enumerate(names) if name.endswith(("+", "-"))]

    def signup_profile(row):
        return ["?" if i in goal_positions else value for i, value in enumerate(row)]

    historical = rows[:HISTORY_SIZE]
    history = ezr.Tbl(chain([names], (
        row for row in historical if all(row[i] != "?" for i in goal_positions)
    )))
    policy = CouponPolicy(history)
    audit = [signup_profile(row) for row in rows[HISTORY_SIZE:HISTORY_SIZE + AUDIT_SIZE]]
    stream = rows[HISTORY_SIZE + AUDIT_SIZE:]

    print("Coupon advice for Sam")
    print(f"This replay starts with {len(history.rows)} past customers and assumes an "
          "initial coupon budget of up to 1 in 5.")
    print("Each decision uses only age, income and children in the household. "
          "The policy learns from recorded shopping activity, response, complaint and "
          "customer-tenure outcomes after each decision.")
    print("The replay reveals outcomes immediately. Customer tenure is a proxy for "
          "staying, and historical outcomes do not measure the extra sales a coupon causes.")
    print(f"We recheck the same {len(audit)} reserved profiles every {CHECK_EVERY} sign-ups "
          f"and look for {STABLE_CHECKS} checks in a row with zero changed decisions.")
    print()

    previous = [policy.send_coupon(profile) for profile in audit]
    unchanged_checks = 0
    confirmed_at = None
    last_change = 0
    sent = 0
    for count, row in enumerate(stream, 1):
        profile = signup_profile(row)
        send = policy.send_coupon(profile)
        sent += send
        print(f"Sign-up {count:4d}  {'Send a discount coupon' if send else 'Skip the coupon'}")
        policy.observe(profile, row)

        if count % CHECK_EVERY == 0 or count == len(stream):
            current = [policy.send_coupon(profile) for profile in audit]
            changed = sum(before != after for before, after in zip(previous, current))
            print(f"  Check after {count:,} sign-ups. {changed} of {len(audit)} "
                  "reserved profiles changed advice.")
            if changed:
                unchanged_checks = 0
                confirmed_at = None
                last_change = count
            elif count % CHECK_EVERY == 0:
                unchanged_checks += 1
                if unchanged_checks == STABLE_CHECKS:
                    confirmed_at = count
                    print("  The advice has now passed the stability check.")
            previous = current

    print(f"\nCoupon decisions  {sent:,} sends and {len(stream) - sent:,} skips "
          f"across {len(stream):,} sign-ups.")
    if confirmed_at is None:
        print(f"Stability  We still need more sign-ups to confirm stability. "
              f"The demo reached {len(stream):,} sign-ups.")
    else:
        print(f"Stability  The advice met the stability rule after {confirmed_at:,} sign-ups "
              f"and held through the final check at {len(stream):,}.")
    if last_change:
        print(f"The last check that found a change was after {last_change:,} sign-ups.")


if __name__ == "__main__":
    main()
