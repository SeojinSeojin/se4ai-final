"""Replay coupon decisions and monitor how much they change as outcomes arrive."""

import argparse
import heapq
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = ("INCOME", "KIDHOME", "TEENHOME", "AGE")
NEIGHBORS = 60
BATCH_SIZE = 100
MAX_CHANGE = 0.05
REQUIRED_CHECKS = 3
COUPON_SHARE = 0.20


class CouponModel:
    def __init__(self, header, seed):
        positions = {name: i for i, name in enumerate(header)}
        self.inputs = [positions[name] for name in SIGNUP_FIELDS]
        self.response = positions["RESPONSE+"]
        self.features = ezr.Tbl([list(SIGNUP_FIELDS)])
        # Use channel purchases for buying, tenure for staying, and complaints
        # as a penalty. Website visits and deal use do not count as purchases.
        goals = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
                 "NUMSTOREPURCHASES+", "CUSTOMER_DAYS+", "COMPLAIN-")
        self.goal_positions = [positions[name] for name in goals]
        reference = ezr.Tbl([list(goals)])
        for row in seed:
            ezr.addRow(reference, [row[i] for i in self.goal_positions])
        self.goals = reference.y
        self.examples = []
        self.learn(seed)

    def profile(self, row):
        return [row[i] for i in self.inputs]

    def learn(self, rows):
        for row in rows:
            response = row[self.response]
            if response == "?":
                continue
            qualities = []
            for col, at in zip(self.goals, self.goal_positions):
                value = row[at]
                if value != "?":
                    scaled = ezr.norm(col, value)
                    qualities.append(scaled if col.goal else 1 - scaled)
                else:
                    qualities.append(0.5)
            buying = mean(qualities[:3])
            # Response is required for reward. Balance buying, tenure and
            # absence of complaints among the historical responders.
            reward = response * mean((buying, qualities[3], qualities[4]))
            profile = ezr.addRow(self.features, self.profile(row))
            self.examples.append((profile, reward))

    def score(self, profile):
        nearest = heapq.nsmallest(
            NEIGHBORS, self.examples,
            key=lambda example: ezr.xdist(self.features, profile, example[0]),
        )
        return mean(reward for _, reward in nearest)


def changed_fraction(previous, current):
    return mean(before != after for before, after in zip(previous, current))


def signup_value(raw):
    value = ezr.atom(raw)
    if value == "?" or type(value) in (int, float):
        return value
    raise argparse.ArgumentTypeError("Enter a number or '?' for a missing value.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, type=signup_value,
                        metavar=("INCOME", "KIDS", "TEENS", "AGE"))
    args = parser.parse_args()

    source = ezr.csv(str(DATA))
    header = next(source)
    rows = list(source)
    Random(42).shuffle(rows)
    seed, calibration, panel, stream = rows[:500], rows[500:700], rows[700:900], rows[900:]
    model = CouponModel(header, seed)

    scores = sorted((model.score(model.profile(row)) for row in calibration), reverse=True)
    # A strict cutoff keeps ties at the boundary from expanding the initial budget.
    cutoff = scores[int(COUPON_SHARE * len(scores))]

    def send(profile):
        return any(value != "?" for value in profile) and model.score(profile) > cutoff

    if args.signup is not None:
        model.learn(stream)
        print("Send a coupon." if send(args.signup) else "Skip the coupon.")
        return

    def panel_decisions():
        return [send(model.profile(row)) for row in panel]

    previous = anchor = panel_decisions()
    consecutive = 0
    stable_since = None
    sent = 0
    first_sent = None
    print("Coupon advice for Sam")
    print("Send a coupon when a sign-up resembles past customers who responded, "
          "bought across our sales channels and had longer tenure.")
    print("The initial cutoff targets up to 20% of calibration customers. "
          "The share can change as new outcomes come in.")
    print("Replaying historical customers in shuffled order as new sign-ups.")
    print("Each batch gets its advice before its purchase and campaign outcomes are used.")
    print("\nFirst five decisions")
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for number, row in enumerate(batch, start + 1):
            decision = send(model.profile(row))
            sent += decision
            if decision and first_sent is None:
                first_sent = number
            if number <= 5:
                print(f"  Sign-up {number} — {'Send a coupon' if decision else 'Skip the coupon'}")

        model.learn(batch)
        if len(batch) < BATCH_SIZE:
            continue
        current = panel_decisions()
        if max(changed_fraction(previous, current),
               changed_fraction(anchor, current)) <= MAX_CHANGE:
            consecutive += 1
            if consecutive == REQUIRED_CHECKS:
                stable_since = start + len(batch)
        else:
            anchor = current
            consecutive = 0
            stable_since = None
        previous = current

    if first_sent is not None and first_sent > 5:
        print(f"  Sign-up {first_sent} — Send a coupon (first recommendation to send)")
    print(f"Recommended coupons for {sent:,} of {len(stream):,} replayed sign-ups "
          f"({sent / len(stream):.1%}).")
    print("\nWhen the advice settled")
    print("Every 100 sign-ups with outcomes, we check the same 200 held-out profiles. "
          "We call the advice steady after three checks with at most 5% of decisions "
          "changing from either the prior check or the start of that run.")
    if stable_since is None:
        print("The advice had not settled by the last full check.")
    else:
        print(f"At the last full check, the advice had been steady since the check "
              f"at {stable_since:,} sign-ups with outcomes beyond the initial training set.")
    print("Tenure is a proxy for staying. Historical responses cannot tell us "
          "how many extra purchases a coupon causes.")
    print("For a new sign-up, run this script with --signup INCOME KIDS TEENS AGE "
          "(quote '?' for any missing value).")


if __name__ == "__main__":
    main()
