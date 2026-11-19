"""Replay coupon decisions using signup details and historical customer outcomes."""

import csv
import math
import random
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
HISTORY_SIZE = 400
PANEL_SIZE = 200
COUPON_PERCENT = 20
STABLE_SIGNUPS = 100


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        goals = [name for name in columns if name.endswith(("+", "-"))]
        customers = []
        for number, row in enumerate(reader, 1):
            values = {}
            for name in columns:
                value = row[name].strip()
                if value in ("?", ""):
                    values[name] = None
                else:
                    values[name] = float(value) if name[0].isupper() else value
            customers.append((number, values))
    return customers, goals


def signup_bins(history):
    bins = {}
    for name in SIGNUP_FIELDS[:2]:
        values = sorted(row[name] for _, row in history if row[name] is not None)
        bins[name] = sorted({values[len(values) * q // 4] for q in (1, 2, 3)})
    return bins


def profile(row, bins):
    return tuple(
        bisect_right(bins[name], row[name])
        if name in bins and row[name] is not None
        else row[name]
        for name in SIGNUP_FIELDS
    )


def outcome_labeler(history, goals):
    # Response is required. The remaining goals determine customer value.
    value_goals = [name for name in goals if name != "RESPONSE+"]
    scales = {}
    for name in value_goals:
        values = [row[name] for _, row in history if row[name] is not None]
        if values and min(values) != max(values):
            scales[name] = (min(values), max(values))

    def value(row):
        scores = []
        for name, (low, high) in scales.items():
            if row[name] is None:
                return None
            scaled = min(1, max(0, (row[name] - low) / (high - low)))
            scores.append(scaled if name.endswith("+") else 1 - scaled)
        return sum(scores) / len(scores)

    historical_values = [value(row) for _, row in history]
    typical = median(score for score in historical_values if score is not None)

    def label(row):
        score = value(row)
        response = row["RESPONSE+"]
        if response is None or score is None:
            return None
        return response > 0 and score >= typical

    return label


class CouponModel:
    """Incremental naive Bayes with smoothed signup-field frequencies."""

    def __init__(self):
        self.totals = Counter()
        self.counts = [Counter() for _ in SIGNUP_FIELDS]
        self.categories = [set() for _ in SIGNUP_FIELDS]

    def learn(self, customer, label):
        if label is None:
            return
        self.totals[label] += 1
        for index, value in enumerate(customer):
            if value is not None:
                self.counts[index][label, value] += 1
                self.categories[index].add(value)

    def score(self, customer):
        positive = self.totals[True]
        negative = self.totals[False]
        odds = math.log((positive + 1) / (negative + 1))
        for index, value in enumerate(customer):
            if value is not None:
                counts = self.counts[index]
                # Leave one category for values the model has yet to see.
                categories = len(self.categories[index]) + 1
                odds += math.log((counts[True, value] + 1) / (positive + categories))
                odds -= math.log((counts[False, value] + 1) / (negative + categories))
        return odds


def panel_policy(model, panel):
    scores = [model.score(customer) for customer in panel]
    quota = len(scores) * COUPON_PERCENT // 100
    cutoff = sorted(scores, reverse=True)[quota]
    # Skip customers tied at the boundary so the panel stays within budget.
    return cutoff, tuple(score > cutoff for score in scores)


def main():
    customers, goals = load_customers()
    # The file has no signup timestamps. A fixed shuffle makes the replay repeatable.
    random.Random(42).shuffle(customers)
    history = customers[:HISTORY_SIZE]
    panel_rows = customers[HISTORY_SIZE:HISTORY_SIZE + PANEL_SIZE]
    signups = customers[HISTORY_SIZE + PANEL_SIZE:]
    bins = signup_bins(history)
    label = outcome_labeler(history, goals)
    model = CouponModel()
    for _, row in history:
        model.learn(profile(row, bins), label(row))
    panel = [profile(row, bins) for _, row in panel_rows]
    cutoff, panel_advice = panel_policy(model, panel)

    print("Coupon advice for Sam")
    print(f"This replay starts with {len(history)} past customers and uses a fixed panel "
          f"of {len(panel)} other customers to track changes in advice.")
    print("Each decision uses income, age, and the numbers of children and teens "
          "at home, assumed available at signup.")
    print("The model looks for customers like past responders with at least typical "
          "overall results across the other marked goals, including purchases, "
          "web visits, tenure and fewer complaints.")
    print("The score predicts recorded customer outcomes. Measuring how many extra "
          "purchases a coupon causes would require a comparison group.")
    print(f"I assumed a coupon budget of about {COUPON_PERCENT} per 100 signups. "
          "The cutoff is set using the fixed panel, so the live send rate can vary.")
    print("The replay shuffles the records and reveals each customer's recorded outcomes "
          "after making their decision. In use, learn from outcomes once they are available.")
    print()

    sent = unchanged = longest = changes = 0
    first_stable = None
    for number, (record, row) in enumerate(signups, 1):
        customer = profile(row, bins)
        send = model.score(customer) > cutoff
        sent += send
        decision = "Send a coupon" if send else "Skip the coupon"
        print(f"Signup {number:4d} (data row {record:4d}): {decision}")

        model.learn(customer, label(row))
        cutoff, next_advice = panel_policy(model, panel)
        if next_advice == panel_advice:
            unchanged += 1
            longest = max(longest, unchanged)
            if unchanged == STABLE_SIGNUPS and first_stable is None:
                first_stable = number
        else:
            unchanged = 0
            changes += 1
        panel_advice = next_advice

    print(f"\nRecommended coupons for {sent} of {len(signups)} signups "
          f"({sent / len(signups):.1%}).")
    print(f"I call the advice stable after {STABLE_SIGNUPS} consecutive new signups "
          "with no change to any decision on the fixed panel.")
    if unchanged >= STABLE_SIGNUPS:
        last_change = len(signups) - unchanged
        print(f"The advice met that rule at signup {last_change + STABLE_SIGNUPS} "
              f"and stayed unchanged through signup {len(signups)}.")
    else:
        if first_stable is not None:
            print(f"The advice first met that rule at signup {first_stable}, "
                  "then changed again.")
        print(f"We need more signups before calling the current advice stable. "
              f"It held for the last {unchanged} signups. "
              f"The longest unchanged run was {longest}.")
    print(f"Panel advice changed after {changes} signups during the replay. "
          "Future outcomes can still change the advice.")


if __name__ == "__main__":
    main()
