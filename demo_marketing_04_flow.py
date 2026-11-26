"""Replay sign-ups and monitor how often coupon advice changes."""

import csv
import random
from bisect import bisect_left
from dataclasses import dataclass
from heapq import nsmallest
from pathlib import Path
from statistics import mean, median, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
MAIL_SHARE = 0.20
BATCH = 100
ALLOWED_CHANGES = 0.05
STABLE_CHECKS = 3


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: float(value) if name[0].isupper() else value
                for name, raw in row.items()
                if not name.endswith("X") and (value := raw.strip()) not in ("?", "")
            }
            for row in csv.DictReader(source)
        ]


@dataclass(frozen=True)
class Example:
    profile: tuple
    outcome: float | None


def prepare_examples(history, customers):
    scales = {}
    for name in PROFILE:
        values = [row[name] for row in history if name in row]
        if values:
            scales[name] = median(values), pstdev(values) or 1

    def profile(row):
        return tuple((row.get(name, center) - center) / scale
                     for name, (center, scale) in scales.items())

    def purchase_count(row):
        return sum(row[name] for name in PURCHASES)

    shopping = sorted(purchase_count(row) for row in history
                      if all(name in row for name in PURCHASES))
    tenure = sorted(row["CUSTOMER_DAYS+"] for row in history if "CUSTOMER_DAYS+" in row)

    def percentile(value, reference):
        return bisect_left(reference, value) / len(reference)

    def outcome(row):
        if not all(name in row for name in (*PURCHASES, "RESPONSE+", "CUSTOMER_DAYS+")):
            return None
        return (0.50 * row["RESPONSE+"]
                + 0.25 * percentile(purchase_count(row), shopping)
                + 0.25 * percentile(row["CUSTOMER_DAYS+"], tenure))

    return [Example(profile(row), outcome(row)) for row in customers]


class CouponPolicy:
    def __init__(self, examples, calibration):
        self.examples = [example for example in examples if example.outcome is not None]
        scores = sorted(self.score(profile) for profile in calibration)
        self.cutoff = scores[int(len(scores) * (1 - MAIL_SHARE))]

    def score(self, profile):
        def distance(example):
            return sum((a - b) ** 2 for a, b in zip(profile, example.profile))

        neighbors = nsmallest(40, self.examples, key=distance)
        return mean(example.outcome for example in neighbors)

    def send(self, profile):
        return self.score(profile) > self.cutoff


def main():
    customers = load_customers()
    random.Random(42).shuffle(customers)
    history_size = len(customers) // 2
    history = customers[:history_size]
    examples = prepare_examples(history, customers)
    learned = examples[:history_size]
    calibration = [example.profile for example in examples[history_size:history_size + 150]]
    panel = [example.profile for example in examples[history_size + 150:history_size + 300]]
    arrivals = examples[history_size + 300:]

    policy = CouponPolicy(learned, calibration)
    anchor = [policy.send(profile) for profile in panel]
    anchor_at = streak = batch_start = 0
    settled_at = None
    mailed = 0
    print("1. Should we send this new customer a discount coupon?")
    print("   Replay of past customers in shuffled order, using age, income and household")
    print("   information as it might be collected at sign-up. Missing answers use the")
    print("   typical value from earlier customers.")
    print("   We aim to mail to about one in five. The score gives campaign response")
    print("   half the weight, and purchase count and time as a customer a quarter each.")
    print("   Time as a customer is a rough stand-in for staying. These records cannot")
    print("   show how many extra purchases the coupon would cause or whether it would")
    print("   make customers stay longer.")
    print()
    reviews = []
    for number, customer in enumerate(arrivals, 1):
        send = policy.send(customer.profile)
        mailed += send
        print(f"   Sign-up {number:>3}  {'Send a coupon' if send else 'Skip the coupon'}")
        # The replay reveals each batch's historical outcomes after all its decisions.
        if number % BATCH == 0 or number == len(arrivals):
            learned.extend(arrivals[batch_start:number])
            batch_start = number
            policy = CouponPolicy(learned, calibration)
            decisions = [policy.send(profile) for profile in panel]
            changed = sum(before != after for before, after in zip(anchor, decisions))
            reviews.append((number, anchor_at, changed))
            if changed / len(panel) > ALLOWED_CHANGES:
                anchor, anchor_at = decisions, number
                streak = 0
                settled_at = None
            elif number % BATCH == 0:
                streak += 1
                if streak == STABLE_CHECKS:
                    settled_at = number

    print(f"   In this replay, {mailed} of {len(arrivals)} sign-ups received a send recommendation.")
    print()
    print("2. When has the coupon advice settled?")
    print(f"   We check the same {len(panel)} customer profiles after each batch. Advice")
    print("   counts as settled after three full batches in a row with at most 5%")
    print("   of recommendations different from the same starting advice. If more")
    print("   change, we restart the count from that check.")
    for number, baseline, changed in reviews:
        reference = f"after {baseline} sign-ups" if baseline else "before the replay"
        print(f"   After {number:>3} sign-ups, {changed:>2} of {len(panel)} decisions changed "
              f"compared with the advice {reference}.")
    if settled_at is None:
        print(f"   The advice had yet to meet this standard at {len(arrivals)} sign-ups.")
    else:
        print(f"   The advice met this standard after {settled_at} sign-ups and held through "
              f"the final check at {len(arrivals)}.")
    print("   In this replay, past outcomes become available after each batch.")
    print("   In practice, updates depend on when those outcomes are available.")


if __name__ == "__main__":
    main()
