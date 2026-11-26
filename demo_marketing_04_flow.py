"""Replay historical customers as sign-ups and track coupon advice."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILE_SIZE = 100
WARMUP = 100
CHECK_EVERY = 50
STABLE_CHECKS = 3
MIN_GROUP = 20
PRIOR_WEIGHT = 20
RESPONSE_LIFT = 0.05

SIGNUP_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
# Each measure is capped and scaled to 0–1 before averaging. These
# illustrative caps are fixed before replay, so future outcomes cannot set them.
BUYING = {
    "NUMDEALSPURCHASES+": 5,
    "NUMWEBPURCHASES+": 10,
    "NUMCATALOGPURCHASES+": 10,
    "NUMSTOREPURCHASES+": 10,
}
CAPS = {
    **BUYING,
    "NUMWEBVISITSMONTH+": 10,
    "RESPONSE+": 1,
    "CUSTOMER_DAYS+": 3650,
    "COMPLAIN-": 1,
}
WEIGHTS = {
    **dict.fromkeys(BUYING, 0.30 / len(BUYING)),
    "NUMWEBVISITSMONTH+": 0.05,
    "RESPONSE+": 0.45,
    "CUSTOMER_DAYS+": 0.15,
    "COMPLAIN-": 0.05,
}


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for row in reader:
            yield {
                name: (None if value.strip() in {"", "?"}
                       else float(value) if name[0].isupper() else value.strip())
                for name, value in row.items()
                if not name.endswith("X")
            }


def cohort(customer):
    income, age, kids, teens = (customer[field] for field in SIGNUP_FIELDS)
    return (
        None if income is None else sum(income >= cut for cut in (40000, 70000)),
        None if age is None else sum(age >= cut for cut in (45, 60)),
        None if kids is None or teens is None else kids + teens > 0,
    )


class Outcomes:
    def __init__(self):
        self.counts = Counter()
        self.totals = Counter()

    def add(self, customer):
        for name, cap in CAPS.items():
            value = customer[name]
            if value is None:
                continue
            scaled = min(1, max(0, value / cap))
            self.totals[name] += 1 - scaled if name.endswith("-") else scaled
            self.counts[name] += 1

    def mean(self, name):
        return self.totals[name] / self.counts[name]


class CouponPolicy:
    def __init__(self):
        self.all = Outcomes()
        self.groups = defaultdict(Outcomes)

    def learn(self, profile, customer):
        self.all.add(customer)
        self.groups[profile].add(customer)

    def advise(self, profile):
        response = "RESPONSE+"
        group = self.groups.get(profile)
        if group is None or group.counts[response] < MIN_GROUP:
            return False, "too few past campaign results for similar customers"

        baseline = {}
        estimated = {}
        for name in WEIGHTS:
            if self.all.counts[name]:
                baseline[name] = self.all.mean(name)
                estimated[name] = (
                    group.totals[name] + PRIOR_WEIGHT * baseline[name]
                ) / (group.counts[name] + PRIOR_WEIGHT)

        response_gap = estimated[response] - baseline[response]
        score_gap = sum(
            WEIGHTS[name] * (estimated[name] - average)
            for name, average in baseline.items()
        )
        send = response_gap >= RESPONSE_LIFT and score_gap > 0
        reason = (
            f"estimated response {estimated[response]:.0%} versus "
            f"{baseline[response]:.0%} overall, "
            f"overall customer score {'above' if score_gap > 0 else 'at or below'} average"
        )
        return send, reason


def main():
    customers = read_customers(DATA)
    reference = [cohort(row) for _, row in zip(range(PROFILE_SIZE), customers)]
    if not reference:
        print("The customer file has no records.")
        return

    print("Should I send this new customer a discount coupon?")
    print("This demo replays historical customers in file order. It sets aside the")
    print("first 100 profiles to check consistency and learns from the next 100 records.")
    print("At sign-up it uses age, income and whether children live at home.")
    print("It sends when similar customers are estimated to respond at least 5 percentage")
    print("points more often than average and score above average across response,")
    print("purchases, web visits, tenure and complaints. Tenure stands in for retention.")
    print("Past response rates cannot tell us how many extra purchases a coupon causes.\n")

    policy = CouponPolicy()
    for _, row in zip(range(WARMUP), customers):
        policy.learn(cohort(row), row)

    previous = [policy.advise(profile)[0] for profile in reference]
    processed = sent = unchanged = 0
    stable_at = None
    checkpoints = []
    for processed, customer in enumerate(customers, 1):
        profile = cohort(customer)
        send, reason = policy.advise(profile)
        sent += send
        print(f"Sign-up {processed:,}: {'Send coupon' if send else 'Skip coupon'} ({reason}).")
        # Reveal the historical outcomes only after issuing this customer's advice.
        policy.learn(profile, customer)
        if processed % CHECK_EVERY == 0:
            current = [policy.advise(probe)[0] for probe in reference]
            changed = sum(old != new for old, new in zip(previous, current))
            checkpoints.append((processed, changed))
            unchanged = unchanged + 1 if changed == 0 else 0
            if unchanged == STABLE_CHECKS:
                stable_at = processed
            elif changed:
                stable_at = None
            previous = current

    print(f"\nRecommended {sent:,} coupons for {processed:,} replayed sign-ups.")
    print("\nWhen did the advice settle?")
    print(f"Every {CHECK_EVERY} sign-ups, we recheck the same {len(reference)} profiles.")
    print(f"We call the advice steady after {STABLE_CHECKS} checks in a row with no changes.")
    if checkpoints:
        print("Recent checks (sign-ups seen / recommendations changed):")
        print("  " + ", ".join(f"{n:,} / {changes}" for n, changes in checkpoints[-5:]))
    final = [policy.advise(profile)[0] for profile in reference]
    if stable_at is not None and final == previous:
        print(f"Advice met that rule at {stable_at:,} new sign-ups after the initial training")
        print(f"and stayed the same at each remaining check through sign-up {processed:,}.")
    else:
        print(f"After {processed:,} new sign-ups, the advice had yet to meet and hold that rule.")
    print("This measures consistency on the same profiles over this replay. Keep")
    print("checking as new results arrive.")


if __name__ == "__main__":
    main()
