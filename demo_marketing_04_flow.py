"""Replay historical customer records as a stream of coupon decisions."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
WARMUP = 200
STABLE_SIGNUPS = 300
PRIOR_CUSTOMERS = 20
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def number(row, column):
    value = row[column].strip()
    return None if value == "?" else float(value)


def signup_profile(row):
    income = number(row, "INCOME")
    kids = number(row, "KIDHOME")
    teens = number(row, "TEENHOME")
    income_band = None if income is None else sum(income >= cut for cut in (35000, 55000, 75000))
    children_at_home = None if kids is None or teens is None else kids + teens > 0
    return income_band, children_at_home


def purchase_count(row):
    counts = [number(row, column) for column in PURCHASES]
    return None if None in counts else sum(counts)


class CouponPolicy:
    def __init__(self, history):
        self.purchase_median = median(
            count for row in history if (count := purchase_count(row)) is not None
        )
        self.tenure_median = median(
            days for row in history if (days := number(row, "CUSTOMER_DAYS+")) is not None
        )
        self.segments = defaultdict(lambda: (0, 0.0))
        self.total = 0.0
        self.count = 0
        for row in history:
            self.learn(row)
        scores = sorted(self.score(signup_profile(row)) for row in history)
        self.cutoff = scores[4 * len(scores) // 5]

    def learn(self, row):
        response = number(row, "RESPONSE+")
        purchases = purchase_count(row)
        tenure = number(row, "CUSTOMER_DAYS+")
        if None in (response, purchases, tenure):
            return
        value = (
            0.60 * response
            + 0.25 * (purchases >= self.purchase_median)
            + 0.15 * (tenure >= self.tenure_median)
        )
        profile = signup_profile(row)
        count, total = self.segments[profile]
        self.segments[profile] = count + 1, total + value
        self.count += 1
        self.total += value

    def score(self, profile):
        count, total = self.segments.get(profile, (0, 0.0))
        average = self.total / self.count
        return (total + PRIOR_CUSTOMERS * average) / (count + PRIOR_CUSTOMERS)

    def recommend(self, profile):
        return self.score(profile) > self.cutoff

    def decisions(self):
        return tuple(
            self.recommend((income, children))
            for income in (0, 1, 2, 3, None)
            for children in (False, True, None)
        )


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = list(csv.DictReader(source))

    policy = CouponPolicy(customers[:WARMUP])
    print(f"Coupon decisions after learning from {WARMUP:,} historical customers")
    print("At sign-up, use reported income and whether children live at home.")
    print("The score emphasizes past campaign response, followed by purchase count and time as a customer.")
    print("Send only above the score that marked the top fifth in the starting sample.")
    print("That cutoff prioritizes a limited budget. The actual send rate can vary.")
    print("This replay uses file order. Each customer's recorded outcomes are revealed after the decision.")
    print("Past response and tenure are proxies. The data cannot tell us what the coupon itself changes.")
    print()

    previous = policy.decisions()
    last_change = 0
    sent = 0
    for number_seen, row in enumerate(customers[WARMUP:], start=1):
        send = policy.recommend(signup_profile(row))
        sent += send
        action = "Send a discount coupon" if send else "Skip the coupon"
        print(f"Sign-up {number_seen:,} (customer record {WARMUP + number_seen:,}) — {action}")
        policy.learn(row)

        current = policy.decisions()
        if current != previous:
            last_change = number_seen
        previous = current

    replayed = len(customers) - WARMUP
    print(f"\nRecommended coupons for {sent:,} of {replayed:,} replayed sign-ups.")
    print(f"We call the advice steady after {STABLE_SIGNUPS} consecutive sign-ups "
          "without a decision change for any sign-up profile.")
    confirmed_at = last_change + STABLE_SIGNUPS
    if confirmed_at > replayed:
        print(f"After {replayed:,} new sign-ups, the current advice has held "
              f"for {replayed - last_change:,} in a row.")
    else:
        print(f"The advice met that rule after {confirmed_at:,} new sign-ups "
              f"and held through sign-up {replayed:,}.")


if __name__ == "__main__":
    main()
