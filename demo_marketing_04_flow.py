"""Replay coupon decisions as historical customer outcomes become available."""

import argparse
import csv
import math
import random
from collections import defaultdict
from itertools import product
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
BATCH = 100
STABLE_BATCHES = 3
PRIOR_WEIGHT = 25


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = (
            {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        )
        return list({tuple(row.items()): row for row in rows}.values())


def segment(profile):
    def band(value, cutoffs):
        return None if value is None else sum(value >= cutoff for cutoff in cutoffs)

    age, income, kids, teens = profile
    return (band(age, (40, 60)), band(income, (35000, 65000)),
            band(kids, (1,)), band(teens, (1,)))


def observed_value(row):
    response, tenure = row["RESPONSE+"], row["CUSTOMER_DAYS+"]
    purchases = [row[name] for name in PURCHASES]
    if response is None or tenure is None or None in purchases:
        return None
    return 0.6 * response + 0.25 * min(sum(purchases) / 20, 1) + (
        0.15 * min(tenure / (5 * 365), 1)
    )


class CouponPolicy:
    def __init__(self, history):
        self.values = defaultdict(lambda: [0.0, 0])
        self.total = 0.0
        self.count = 0
        self.learn(history)
        scores = sorted(self.score(segment(tuple(row[name] for name in SIGNUP)))
                        for row in history)
        self.cutoff = scores[math.ceil(0.8 * len(scores)) - 1]

    def learn(self, customers):
        for row in customers:
            value = observed_value(row)
            if value is None:
                continue
            group = segment(tuple(row[name] for name in SIGNUP))
            stats = self.values[group]
            stats[0] += value
            stats[1] += 1
            self.total += value
            self.count += 1

    def score(self, group):
        total, count = self.values.get(group, (0, 0))
        average = self.total / self.count if self.count else 0
        return (total + PRIOR_WEIGHT * average) / (count + PRIOR_WEIGHT)

    def send(self, group):
        return self.score(group) > self.cutoff

    def decisions(self):
        groups = product((0, 1, 2, None), (0, 1, 2, None),
                         (0, 1, None), (0, 1, None))
        return tuple(self.send(group) for group in groups)


def advice(send):
    return "Send a discount coupon" if send else "Skip the discount coupon"


def replay(customers, policy):
    previous = policy.decisions()
    unchanged = 0
    sent = 0
    pending = []
    print("Coupon decisions in a simulated sign-up stream")
    for number, row in enumerate(customers, 1):
        send = policy.send(segment(tuple(row[name] for name in SIGNUP)))
        sent += send
        print(f"  Sign-up {number:,}. {advice(send)}.")
        pending.append(row)
        if len(pending) == BATCH:
            policy.learn(pending)
            pending.clear()
            current = policy.decisions()
            unchanged = unchanged + 1 if current == previous else 0
            previous = current

    print(f"\nThe policy would send {sent:,} coupons for {len(customers):,} sign-ups.")
    print("When did the advice settle?")
    print(f"  We look for {STABLE_BATCHES} updates in a row with the same advice"
          " for every sign-up profile, including profiles with missing answers.")
    checked = len(customers) - len(pending)
    if unchanged >= STABLE_BATCHES:
        reached = checked - (unchanged - STABLE_BATCHES) * BATCH
        print(f"  The current stretch met that mark after {reached:,} new sign-ups.")
        print(f"  It held through the latest update at {checked:,} sign-ups.")
    else:
        print(f"  We haven't seen enough yet. At {checked:,} new sign-ups,"
              f" the advice had held for {unchanged} updates in a row.")
    if pending:
        print(f"  The last {len(pending)} sign-ups are part of the next update.")


def signup_value(value):
    if value == "?":
        return None
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("use a nonnegative number or ?")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, type=signup_value,
                        metavar=("AGE", "INCOME", "KIDS", "TEENS"),
                        help="score one new sign-up; use '?' for a missing answer")
    args = parser.parse_args()
    customers = read_customers()
    random.Random(42).shuffle(customers)
    split = len(customers) // 3
    policy = CouponPolicy(customers[:split])
    stream = customers[split:]

    if args.signup is not None:
        complete = len(stream) // BATCH * BATCH
        policy.learn(stream[:complete])
        print(f"{advice(policy.send(segment(args.signup)))}.")
        return

    print(f"We start with {split:,} customer records and replay the rest in shuffled order.")
    print("Each decision uses only age, income, and the numbers of children and teens.")
    print("The score gives 60% weight to past campaign response, 25% to purchases"
          " (up to 20), and 15% to time as a customer (up to five years).")
    print("Time as a customer is a rough stand-in for retention.")
    print("The starting cutoff targets roughly the highest-scoring fifth."
          " The share can change as the model learns.")
    print(f"We make each decision before using that customer's outcomes and"
          f" update after every {BATCH} sign-ups in the replay.")
    replay(stream, policy)
    print("\nThis replay measures how steady the advice is."
          " A randomized coupon test can measure how many extra sales coupons generate.")
    print("For a new sign-up, run python demo_marketing_04_flow.py --signup 45 55000 1 0")


if __name__ == "__main__":
    main()
