"""Replay sign-ups and monitor whether coupon decisions settle."""

import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

DATA = Path(__file__).parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
REPLAY_START = 400
PANEL_SIZE = 200
CHECK_EVERY = 50
COUPON_SHARE = 0.20
MAX_CHANGE = 0.05
STABLE_CHECKS = 3
PRIOR_COUNT = 20


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        goals = [name for name in fields if name.endswith(("+", "-"))]
        customers = [
            {
                name: None if row[name] == "?" else
                float(row[name]) if name[0].isupper() else row[name]
                for name in fields
            }
            for row in reader
        ]
    return goals, customers


class CouponModel:
    def __init__(self, goals, history):
        self.groups = (
            ("RESPONSE+",),
            tuple(name for name in goals if "PURCHASES" in name or "VISITS" in name),
            ("CUSTOMER_DAYS+", "COMPLAIN-"),
        )
        self.bounds = {}
        for name in goals:
            values = [row[name] for row in history if row[name] is not None]
            if values and min(values) < max(values):
                self.bounds[name] = min(values), max(values)
        self.cuts = {}
        for name in ("INCOME", "AGE"):
            values = sorted(row[name] for row in history if row[name] is not None)
            self.cuts[name] = (
                sorted({values[len(values) * part // 5] for part in range(1, 5)})
                if values else []
            )
        self.total = 0.0
        self.count = 0
        self.buckets = defaultdict(lambda: (0.0, 0))
        for row in history:
            self.learn(row)

    def profile(self, row):
        for name in SIGNUP_FIELDS:
            value = row[name]
            if value is not None and name in self.cuts:
                value = sum(value > cut for cut in self.cuts[name])
            yield name, value

    def outcome(self, row):
        groups = []
        for group in self.groups:
            scores = []
            for name in group:
                value = row[name]
                if value is None or name not in self.bounds:
                    continue
                low, high = self.bounds[name]
                score = min(1.0, max(0.0, (value - low) / (high - low)))
                scores.append(1 - score if name.endswith("-") else score)
            if scores:
                groups.append(mean(scores))
        return mean(groups) if groups else None

    def learn(self, row):
        outcome = self.outcome(row)
        if outcome is None:
            return
        self.total += outcome
        self.count += 1
        for key in self.profile(row):
            total, count = self.buckets[key]
            self.buckets[key] = total + outcome, count + 1

    def score(self, row):
        baseline = self.total / self.count
        estimates = []
        for key in self.profile(row):
            total, count = self.buckets.get(key, (0.0, 0))
            estimates.append((total + PRIOR_COUNT * baseline) / (count + PRIOR_COUNT))
        return mean(estimates)


def coupon_cutoff(scores):
    # A strict cutoff keeps ties from spending beyond the panel allowance.
    allowance = int(len(scores) * COUPON_SHARE)
    return sorted(scores, reverse=True)[allowance]


def main():
    goals, customers = read_customers()
    # The snapshot has no arrival timestamps for a live feed.
    Random(42).shuffle(customers)
    history = customers[:REPLAY_START]
    panel = customers[REPLAY_START:REPLAY_START + PANEL_SIZE]
    stream = customers[REPLAY_START + PANEL_SIZE:]
    model = CouponModel(goals, history)

    print("Coupon advice for Sam")
    print("This demo replays past customers in a fixed, shuffled order.")
    print(f"It starts with {len(history)} past customers and checks advice on a separate")
    print(f"reference group of {len(panel)} customers.")
    print("Decisions use only income, age and the number of children and teens at home.")
    print("The score gives equal weight to campaign response, shopping activity,")
    print("and signs of staying, measured by customer tenure and complaints.")
    print("The coupon cutoff targets up to 20% of a separate reference group.")
    print("The share of incoming customers who qualify can vary.")
    print("The replay feeds in each customer's later results only after their decision.")
    print("For live use, those results would arrive after a follow-up period. The")
    print("model estimates who is likely to do well. Measuring who buys")
    print("because of the coupon would require a comparison with no-coupon customers.")
    print()

    scores = [model.score(row) for row in panel]
    cutoff = coupon_cutoff(scores)
    previous = [score > cutoff for score in scores]
    streak = 0
    stable_at = None
    coupons = 0
    for number, row in enumerate(stream, 1):
        send = model.score(row) > cutoff
        coupons += send
        print(f"Sign-up {number:4d}  {'Send coupon' if send else 'Skip coupon'}")
        model.learn(row)
        if number % CHECK_EVERY and number != len(stream):
            continue
        scores = [model.score(customer) for customer in panel]
        cutoff = coupon_cutoff(scores)
        current = [score > cutoff for score in scores]
        changes = sum(before != after for before, after in zip(previous, current))
        print(f"  After {number} sign-ups, {changes} of {len(panel)} reference "
              f"decisions changed ({changes / len(panel):.1%}).")
        previous = current
        if changes / len(panel) <= MAX_CHANGE:
            streak += 1
            if streak == STABLE_CHECKS:
                stable_at = number
        else:
            streak = 0
            stable_at = None

    print()
    print(f"Recommended coupons for {coupons} of {len(stream)} sign-ups.")
    print()
    print("When has the advice settled?")
    print("The rule is at most 5% of reference decisions changing at each of")
    print("three consecutive checks. A later check above 5% resets the count.")
    if stable_at is None:
        print(f"The advice had yet to settle by the end of the {len(stream)}-sign-up replay.")
    else:
        print(f"The advice met that rule after {stable_at} new sign-ups and")
        print(f"stayed within it through the end of the {len(stream)}-sign-up replay.")


if __name__ == "__main__":
    main()
