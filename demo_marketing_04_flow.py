"""Replay historical customer records as signups and later campaign outcomes."""

import csv
import random
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SEND_THRESHOLD = 0.20
STABLE_SIGNUPS = 100
PRIOR_CUSTOMERS = 20


def number(row, column):
    value = row[column]
    return None if value == "?" else float(value)


def band(value, low, high):
    if value is None:
        return None
    return sum(value >= cut for cut in (low, high))


def profile(row):
    kids = number(row, "KIDHOME")
    teens = number(row, "TEENHOME")
    children_at_home = True if kids or teens else None if None in (kids, teens) else False
    return (
        band(number(row, "AGE"), 45, 60),
        band(number(row, "INCOME"), 35_000, 65_000),
        children_at_home,
    )


class ResponseModel:
    def __init__(self):
        self.customers = Counter()
        self.responses = Counter()
        self.total = 0
        self.responded = 0

    def learn(self, customer, response):
        if response is None:
            return
        self.customers[customer] += 1
        self.responses[customer] += int(response)
        self.total += 1
        self.responded += int(response)

    def estimate(self, customer):
        overall_rate = (self.responded + 1) / (self.total + 2)
        return (
            self.responses[customer] + PRIOR_CUSTOMERS * overall_rate
        ) / (self.customers[customer] + PRIOR_CUSTOMERS)

    def send(self, customer):
        return self.estimate(customer) >= SEND_THRESHOLD


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        records = [
            (profile(row), number(row, "RESPONSE+"))
            for row in csv.DictReader(source)
        ]

    random.Random(42).shuffle(records)
    history_end = len(records) * 3 // 5
    panel_end = len(records) * 4 // 5
    history = records[:history_end]
    panel = tuple(dict.fromkeys(customer for customer, _ in records[history_end:panel_end]))
    signups = records[panel_end:]

    model = ResponseModel()
    for customer, response in history:
        model.learn(customer, response)

    print("Coupon advice for Sam")
    print(
        "Send a coupon when the estimated campaign response rate is at least "
        f"{SEND_THRESHOLD:.0%}. This is a starting cutoff for a limited budget."
    )
    print(
        "The estimate uses age, income and children at home. Similar customers' "
        "response rates are blended with the overall rate when records are sparse."
    )
    print(
        "The demo shuffles historical records, makes each signup decision, "
        "then reveals that customer's recorded campaign outcome for learning."
    )
    print(
        "Campaign response is the outcome measured here. Extra sales caused by "
        "the coupon and future retention remain unknown."
    )
    print()

    previous = tuple(model.send(customer) for customer in panel)
    last_change = sent = 0
    for signup, (customer, response) in enumerate(signups, start=1):
        estimate = model.estimate(customer)
        send = model.send(customer)
        sent += send
        action = "SEND a coupon" if send else "SKIP the coupon"
        print(f"Signup {signup:>3} | {action} | Estimated response {estimate:.1%}")

        model.learn(customer, response)
        current = tuple(model.send(customer) for customer in panel)
        if current != previous:
            last_change = signup
        previous = current

    unchanged = len(signups) - last_change
    print(f"\nRecommended sending {sent} coupons for {len(signups)} signups.")
    print(
        f"Stability means {STABLE_SIGNUPS} consecutive signups without a "
        f"send/skip decision changing for any of {len(panel)} fixed customer profiles."
    )
    if unchanged >= STABLE_SIGNUPS:
        print(
            f"The current stable run reached that mark after signup "
            f"{last_change + STABLE_SIGNUPS}. At the end of the replay, "
            f"the panel's advice had stayed the same for {unchanged} signups."
        )
    else:
        print(
            f"Keep learning. The panel's advice had stayed the same for "
            f"{unchanged} signups when the replay ended."
        )


if __name__ == "__main__":
    main()
