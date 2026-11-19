"""Replay coupon recommendations and check whether they settle down."""

import argparse
from bisect import bisect_right
from collections import Counter
import csv
import json
import math
from pathlib import Path


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
WARMUP = 200
BATCH = 50
PANEL_SIZE = 200
QUIET_BATCHES = 4
COUPON_SHARE = 0.20
PURCHASE_COLUMNS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
# These fields describe the household, rather than activity after joining.
FEATURES = {
    "INCOME": (30000, 50000, 70000, 90000),
    "KIDHOME": (),
    "TEENHOME": (),
    "MARITAL_MARRIED": (),
    "MARITAL_TOGETHER": (),
    "EDUCATION_BASIC": (),
    "EDUCATION_GRADUATION": (),
    "EDUCATION_MASTER": (),
    "EDUCATION_PHD": (),
}


def number(value):
    return None if value in (None, "", "?") else float(value)


def profile(row):
    values = []
    for name, boundaries in FEATURES.items():
        value = number(row.get(name))
        if value is not None and boundaries:
            value = bisect_right(boundaries, value)
        values.append(value)
    return tuple(values)


def good_outcome(row):
    response = number(row["RESPONSE+"])
    complaint = number(row["COMPLAIN-"])
    purchases = [number(row[name]) for name in PURCHASE_COLUMNS]
    if response is None or complaint is None or None in purchases:
        return None
    return response == 1 and complaint == 0 and sum(purchases) >= 5


class CouponModel:
    """Estimate relative likelihood using smoothed household frequencies."""

    def __init__(self):
        self.classes = Counter()
        self.values = [Counter() for _ in FEATURES]
        self.observed = [Counter() for _ in FEATURES]

    def learn(self, features, outcome):
        if outcome is None:
            return
        self.classes[outcome] += 1
        for index, value in enumerate(features):
            if value is not None:
                self.values[index][outcome, value] += 1
                self.observed[index][outcome] += 1

    def score(self, features):
        log_odds = math.log((self.classes[True] + 1) / (self.classes[False] + 1))
        for index, (value, boundaries) in enumerate(zip(features, FEATURES.values())):
            if value is None:
                continue
            categories = len(boundaries) + 1 if boundaries else (3 if index in (1, 2) else 2)
            counts = self.values[index]
            totals = self.observed[index]
            positive = (counts[True, value] + 1) / (totals[True] + categories)
            negative = (counts[False, value] + 1) / (totals[False] + categories)
            log_odds += math.log(positive / negative)
        return log_odds

    def cutoff(self, reference):
        scores = sorted(self.score(features) for features in reference)
        # Require a strictly higher score, so ties at the budget boundary are skipped.
        return scores[len(scores) - math.floor(len(scores) * COUPON_SHARE) - 1]


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = list(enumerate(csv.DictReader(source), start=1))
    # At a common snapshot, higher tenure means an earlier signup.
    rows.sort(key=lambda item: -(number(item[1]["CUSTOMER_DAYS+"]) or 0))
    return [(row_id, profile(row), good_outcome(row)) for row_id, row in rows]


def answer(send):
    return "Send a coupon" if send else "Skip the coupon"


def learn_batch(model, customers, reference):
    for _, features, outcome in customers:
        model.learn(features, outcome)
        reference.append(features)


def replay(customers):
    history, panel = customers[:-PANEL_SIZE], customers[-PANEL_SIZE:]
    model = CouponModel()
    reference = []
    learn_batch(model, history[:WARMUP], reference)
    cutoff = model.cutoff(reference)
    previous = [model.score(features) > cutoff for _, features, _ in panel]
    last_change = WARMUP
    quiet_batches = 0
    sent = 0

    print("Should I send this new customer a discount coupon?")
    print(f"Replay starts after learning from the first {WARMUP} customers.")
    print("Customer numbers refer to data rows in the CSV, excluding the header.")
    for start in range(WARMUP, len(history), BATCH):
        batch = history[start:start + BATCH]
        for row_id, features, _ in batch:
            send = model.score(features) > cutoff
            sent += send
            print(f"Customer {row_id}: {answer(send)}")
        learn_batch(model, batch, reference)
        cutoff = model.cutoff(reference)
        current = [model.score(features) > cutoff for _, features, _ in panel]
        if current != previous:
            last_change = start + len(batch)
            quiet_batches = 0
        elif len(batch) == BATCH:
            quiet_batches += 1
        previous = current

    for (row_id, _, _), send in zip(panel, previous):
        sent += send
        print(f"Customer {row_id}: {answer(send)}")
    print(f"Coupon recommendations: {sent} of {len(customers) - WARMUP} replayed sign-ups.")

    print("\nHave I seen enough sign-ups for the advice to settle?")
    print(f"I checked the same {PANEL_SIZE} recent profiles after each update. "
          f"My rule requires {QUIET_BATCHES} full batches of {BATCH} sign-ups "
          "in a row with every recommendation unchanged.")
    if quiet_batches >= QUIET_BATCHES:
        confirmed = last_change + QUIET_BATCHES * BATCH
        print(f"Yes, in this replay. The latest stable stretch started at {last_change:,} "
              f"sign-ups and met the rule at {confirmed:,}.")
    else:
        print(f"The advice had yet to settle by the end of the replay. At {len(history):,} training sign-ups, "
              f"it had held steady for {quiet_batches} full batches in a row.")
    print("The replay orders customers by recorded tenure and uses historical outcomes "
          "after each batch. Live updates need time for those outcomes to arrive.")
    print("The score favors customers who responded, made at least five purchases "
          "across web, catalog and stores, and had no recorded complaint. "
          "The data does not show future retention or whether a coupon caused a purchase.")
    print("The cutoff targets the top fifth of historical scores. "
          "The share among new sign-ups can vary.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", type=json.loads, metavar="JSON",
                        help="score a new sign-up using CSV field names and historical outcomes")
    args = parser.parse_args()
    customers = read_customers()
    if args.signup is None:
        replay(customers)
        return
    if not isinstance(args.signup, dict) or not any(name in args.signup for name in FEATURES):
        parser.error("--signup requires a JSON object with at least one sign-up field: "
                     + ", ".join(FEATURES))
    try:
        features = profile(args.signup)
    except (TypeError, ValueError):
        parser.error("sign-up fields must be numeric or '?' for missing")
    if all(value is None for value in features):
        parser.error("provide at least one known sign-up value")
    model = CouponModel()
    reference = []
    learn_batch(model, customers, reference)
    print(answer(model.score(features) > model.cutoff(reference)))


if __name__ == "__main__":
    main()
