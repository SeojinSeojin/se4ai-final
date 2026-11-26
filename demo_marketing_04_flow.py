"""Replay historical customer profiles and learn a coupon policy using only signup fields."""

import argparse
import csv
import math
import random
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
COUPON_SHARE = 0.15
BATCH_SIZE = 100
WARMUP = 300
STABLE_BATCHES = 3
MAX_CHANGE = 0.02

# Broad, fixed bands avoid learning cutoffs from evaluation customers.
SIGNUP_BANDS = {
    "INCOME": (30000, 50000, 70000, 90000),
    "AGE": (35, 45, 55, 65),
    "KIDHOME": (0.5, 1.5),
    "TEENHOME": (0.5, 1.5),
}


def signup_profile(row):
    return tuple(
        None if row[field] == "?" else bisect_right(cutoffs, float(row[field]))
        for field, cutoffs in SIGNUP_BANDS.items()
    )


def objective_scales(history, fields):
    scales = {}
    for field in fields:
        values = sorted(float(row[field]) for row in history if row[field] != "?")
        if values:
            scales[field] = (values[0], values[math.floor(0.95 * (len(values) - 1))])
    return scales


def observed_value(row, scales):
    parts = []
    for field, (low, high) in scales.items():
        if row[field] == "?":
            continue
        value = float(row[field])
        if high == low:
            scaled = float(value > low)
        else:
            scaled = max(0.0, min(1.0, (value - low) / (high - low)))
        if field.endswith("-"):
            scaled = 1 - scaled
        # Give campaign response half the total weight with this file's header.
        parts.append((len(scales) - 1 if field == "RESPONSE+" else 1, scaled))
    weight = sum(weight for weight, _ in parts)
    return sum(weight * value for weight, value in parts) / weight if weight else None


class CouponPolicy:
    def __init__(self):
        self.count = 0
        self.total = 0.0
        self.bands = defaultdict(lambda: [0, 0.0])
        self.cutoff = math.inf

    def learn(self, row, scales):
        value = observed_value(row, scales)
        if value is None:
            return
        self.count += 1
        self.total += value
        for index, band in enumerate(signup_profile(row)):
            if band is not None:
                stats = self.bands[index, band]
                stats[0] += 1
                stats[1] += value

    def score(self, row):
        average = self.total / self.count if self.count else 0.0
        estimates = []
        for index, band in enumerate(signup_profile(row)):
            if band is not None:
                count, total = self.bands.get((index, band), (0, 0.0))
                # Pull sparse groups toward the overall average.
                estimates.append((total + 25 * average) / (count + 25))
        return sum(estimates) / len(estimates) if estimates else average

    def calibrate(self, profiles):
        scores = sorted((self.score(row) for row in profiles), reverse=True)
        slots = int(len(scores) * COUPON_SHARE)
        self.cutoff = scores[slots]

    def recommend(self, signup):
        """Call with the four raw signup fields, using '?' for missing values."""
        # Hold back ties at the budget boundary.
        return self.score(signup) > self.cutoff


def coupon_advice(send):
    return "Send a discount coupon" if send else "Skip the discount coupon"


def main():
    parser = argparse.ArgumentParser(description="Replay coupon advice or score a new signup.")
    parser.add_argument(
        "--signup", nargs=4, metavar=("INCOME", "AGE", "CHILDREN", "TEENS"),
        help="give the four signup fields in order, using ? for any missing value",
    )
    args = parser.parse_args()
    if args.signup is not None:
        signup = dict(zip(SIGNUP_BANDS, args.signup))
        try:
            signup_profile(signup)
        except ValueError:
            parser.error("signup fields must be numbers or '?'")

    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        goals = [field for field in reader.fieldnames if field.endswith(("+", "-"))]
        rows = list(reader)

    random.Random(42).shuffle(rows)
    calibration = rows[:200]
    panel = rows[200:400]
    history = rows[400:]
    scales = objective_scales(history[:WARMUP], goals)
    policy = CouponPolicy()
    for row in history[:WARMUP]:
        policy.learn(row, scales)
    policy.calibrate(calibration)
    previous = [policy.recommend(row) for row in panel]

    if args.signup is None:
        print("Coupon advice for Sam")
    else:
        for row in history[WARMUP:]:
            policy.learn(row, scales)
        policy.calibrate(calibration)
        print(coupon_advice(policy.recommend(signup)) + ".")
        return
    print("I assume the budget covers up to 15 in 100 customers with a similar signup mix.")
    print("I use income, age and the numbers of children and teens in the household.")
    print("Past campaign response gets half the weight. Purchase counts, web visits,")
    print("customer tenure and fewer complaints share the rest.")
    print("Tenure is a rough proxy for staying. These records cannot tell us how many")
    print("extra purchases a coupon would cause.")
    print("The demo replays historical profiles in shuffled order. For each signup,")
    print("the coupon decision comes before the model sees that batch's outcomes.")
    print()
    print("When does the advice settle?")
    print("I check the same 200 separate profiles after each 100 customer outcomes.")
    print("Advice counts as steady after three checks in a row with at most 2%")
    print("of decisions changing at each check. I also check any final partial batch.")

    streak = 0
    steady_at = None
    last_break = None
    examples = {}
    for start in range(WARMUP, len(history), BATCH_SIZE):
        batch = history[start:start + BATCH_SIZE]
        for number, row in enumerate(batch, start + 1):
            decision = policy.recommend(row)
            examples.setdefault(decision, number)
        for row in batch:
            policy.learn(row, scales)
        policy.calibrate(calibration)
        current = [policy.recommend(row) for row in panel]
        changed = sum(before != after for before, after in zip(previous, current))
        seen = start + len(batch)
        if changed > MAX_CHANGE * len(panel):
            streak = 0
            if steady_at is not None:
                last_break = seen
        elif len(batch) == BATCH_SIZE:
            streak += 1
            if streak == STABLE_BATCHES and steady_at is None:
                steady_at = seen
        previous = current

    if steady_at is None:
        print(f"The advice did not meet that rule after {len(history):,} customer outcomes.")
    else:
        print(f"The advice first met that rule after {steady_at:,} customer outcomes.")
        if last_break is None:
            print(f"Later checks through {len(history):,} outcomes stayed within the limit.")
        else:
            print(f"The advice later exceeded the limit, most recently at {last_break:,} outcomes.")

    print()
    print("Example decisions made as customers signed up")
    for decision, number in sorted(examples.items(), reverse=True):
        print(f"Replay signup {number:,} — {coupon_advice(decision)}.")
    print('To score a new signup, run python demo_marketing_04_flow.py --signup 58000 45 0 1')
    print('Enter income, age, children and teens in that order. Use "?" for a missing field.')

    selected = [row for row, send in zip(panel, previous) if send]
    print(f"The latest policy would send {len(selected)} coupons on the 200-profile check.")
    responders = [float(row["RESPONSE+"]) for row in selected if row["RESPONSE+"] != "?"]
    overall = [float(row["RESPONSE+"]) for row in panel if row["RESPONSE+"] != "?"]
    if responders and overall:
        print(f"Past campaign response was {sum(responders) / len(responders):.1%} among")
        print(f"those selected and {sum(overall) / len(overall):.1%} across all check profiles.")


if __name__ == "__main__":
    main()
