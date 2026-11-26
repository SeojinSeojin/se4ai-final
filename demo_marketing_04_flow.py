"""Replay historical sign-ups and measure coupon decision stability."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
WARMUP = 200
PANEL_SIZE = 100
CHECK_EVERY = 100
COUPON_SHARE = 0.20
STABLE_CHECKS = 3
TOLERANCE = 0.05
SHRINKAGE = 10
SIGNUP_FIELDS = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}


def read_data():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)

        def parse(name, value):
            if value in ("?", "", None):
                return None
            return float(value) if name[0].isupper() else value

        names = [name for name in reader.fieldnames if not name.endswith("X")]
        rows = [
            {name: parse(name, row[name]) for name in names}
            for row in reader
        ]
    features = [
        name for name in names
        if not name.endswith(("+", "-"))
        and (name in SIGNUP_FIELDS or name.startswith(("MARITAL_", "EDUCATION_")))
    ]
    goals = [name for name in names if name.endswith(("+", "-"))]
    return rows, features, goals


def numeric_values(rows, name):
    return sorted(
        row[name] for row in rows
        if isinstance(row[name], float) and isfinite(row[name])
    )


class CouponModel:
    def __init__(self, warmup, features, goals):
        self.bins = {}
        for name in features:
            values = numeric_values(warmup, name)
            cuts = (values[len(values) * i // 4] for i in (1, 2, 3)) if values else ()
            self.bins[name] = sorted(set(cuts))

        self.ranges = {}
        for name in goals:
            values = numeric_values(warmup, name)
            if values and values[0] < values[-1]:
                self.ranges[name] = values[0], values[-1]
        self.total = self.count = 0
        self.stats = defaultdict(lambda: (0, 0.0))
        for row in warmup:
            self.learn(row)

    def groups(self, row):
        for name, cuts in self.bins.items():
            value = row[name]
            if isinstance(value, float):
                value = sum(value > cut for cut in cuts) if isfinite(value) else None
            yield name, value

    def learn(self, row):
        outcomes = []
        for name, (low, high) in self.ranges.items():
            value = row[name]
            if isinstance(value, float) and isfinite(value):
                scaled = min(1, max(0, (value - low) / (high - low)))
                outcomes.append(scaled if name.endswith("+") else 1 - scaled)
        if not outcomes:
            return
        quality = sum(outcomes) / len(outcomes)
        self.total += quality
        self.count += 1
        for group in self.groups(row):
            count, total = self.stats[group]
            self.stats[group] = count + 1, total + quality

    def score(self, row):
        baseline = self.total / self.count if self.count else 0.5
        estimates = []
        for group in self.groups(row):
            count, total = self.stats.get(group, (0, 0.0))
            estimates.append((total + SHRINKAGE * baseline) / (count + SHRINKAGE))
        return sum(estimates) / len(estimates) if estimates else baseline


def panel_decisions(model, panel):
    scores = [model.score(row) for row in panel]
    slots = int(len(panel) * COUPON_SHARE)
    # Keep ties at the budget boundary out of the mailing list.
    cutoff = sorted(scores, reverse=True)[slots]
    return cutoff, [score > cutoff for score in scores]


def main():
    rows, features, goals = read_data()
    warmup = rows[:WARMUP]
    panel_end = WARMUP + PANEL_SIZE
    panel = rows[WARMUP:panel_end]
    stream = rows[panel_end:]
    if len(panel) < PANEL_SIZE or not stream:
        print("There are too few records to start the coupon replay and check stability.")
        return
    model = CouponModel(warmup, features, goals)
    cutoff, previous = panel_decisions(model, panel)
    streak = 0
    stable_since = None

    print("Coupon advice for Sam")
    print(f"I started with {WARMUP} past records and set aside {PANEL_SIZE} "
          "customers to check whether the advice changes.")
    print("I replay the remaining records in file order as new sign-ups. I use income, "
          "age, household, marital status and education for each decision.")
    print("I score expected purchasing and engagement, campaign response, customer "
          "tenure and fewer complaints using the outcomes marked in the file.")
    print("The cutoff targets up to 20 coupons per 100 customers like the check group. "
          "Actual send rates can vary as new customers differ from that group.")
    print("The records show past outcomes. They cannot tell us how many extra "
          "purchases a coupon would cause.")
    print("After each recommendation, I use that record's historical outcomes to "
          "update the model. In practice those outcomes would arrive later.")

    for number, row in enumerate(stream, 1):
        decision = "SEND a coupon" if model.score(row) > cutoff else "SKIP the coupon"
        print(f"New sign-up {number:4d} (data record {panel_end + number:4d})  {decision}")
        model.learn(row)

        if number % CHECK_EVERY == 0 or number == len(stream):
            cutoff, current = panel_decisions(model, panel)
            changes = sum(before != after for before, after in zip(previous, current))
            print(f"Stability check after {number} new sign-ups  "
                  f"{changes} of {len(panel)} coupon decisions changed.")
            previous = current
            if changes / len(panel) <= TOLERANCE:
                # A partial final interval can invalidate stability but cannot confirm it.
                if number % CHECK_EVERY == 0:
                    streak += 1
                    if streak == STABLE_CHECKS:
                        stable_since = number
            else:
                streak = 0
                stable_since = None

    print("\nHave we seen enough new sign-ups?")
    print("I call the advice steady when at most 5 of the same 100 customers switch "
          "decisions at each of three consecutive 100-sign-up checks.")
    if stable_since is None:
        print(f"No. After {len(stream)} new sign-ups, the advice did not meet "
              "that standard through the end of the replay.")
    else:
        print(f"Yes, by that standard. The advice became steady after {stable_since} "
              f"new sign-ups and stayed within the limit through sign-up {len(stream)}.")


if __name__ == "__main__":
    main()
