"""Replay coupon decisions for new sign-ups using historical customer records."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import CHANNELS, RESPONSE, TENURE, purchases, read_customers
from demo_marketing_02_guess import SIGNUP, predict


SEED_SIZE = 200
PANEL_SIZE = 100
BATCH_SIZE = 100
MAX_FLIPS = 5
STABLE_CHECKS = 3
OUTCOMES = (RESPONSE, *CHANNELS, TENURE)


def main():
    customers = read_customers()
    Random(42).shuffle(customers)
    panel = customers[:PANEL_SIZE]
    history = [
        customer for customer in customers[PANEL_SIZE:PANEL_SIZE + SEED_SIZE]
        if all(customer[1][name] is not None for name in OUTCOMES)
    ]
    signups = customers[PANEL_SIZE + SEED_SIZE:]
    purchase_baseline = mean(purchases(row) for _, row in history) or 1
    tenure_baseline = mean(row[TENURE] for _, row in history) or 1

    def score(profile):
        (response, web, catalog, store, tenure), _ = predict(
            profile, history, SIGNUP, OUTCOMES
        )
        shopping = (web + catalog + store) / purchase_baseline
        tenure = tenure / tenure_baseline
        return response * (shopping + tenure) / 2

    def check_panel():
        scores = [score(row) for _, row in panel]
        coupon_slots = len(scores) // 5
        cutoff = sorted(scores, reverse=True)[coupon_slots]
        return cutoff, [value > cutoff for value in scores]

    print("1. Should I send this new customer a discount coupon?")
    print("We shuffle historical records to simulate arrivals and start with 200 records.")
    print("We use age, income, and the number of children and teens at home.")
    print("We favor customers whose peers accepted offers, shopped often, and had longer tenure.")
    print("We assume a budget targeting roughly one in five. Sign-ups must score above")
    print("the cutoff set by the same 100 reference profiles. Actual volume can vary.")
    print("Longer recorded tenure stands in for staying. Coupon impact is unknown.")

    cutoff, previous = check_panel()
    checkpoints = []
    for start in range(0, len(signups), BATCH_SIZE):
        batch = signups[start:start + BATCH_SIZE]
        for line, row in batch:
            send = any(row[name] is not None for name in SIGNUP) and score(row) > cutoff
            print(f"CSV line {line:,}  {'Send coupon' if send else 'Skip coupon'}")

        # Learn from this batch only after its historical outcomes are revealed.
        history.extend(
            customer for customer in batch
            if all(customer[1][name] is not None for name in OUTCOMES)
        )
        cutoff, current = check_panel()
        flips = sum(before != after for before, after in zip(previous, current))
        checkpoints.append((start + len(batch), flips))
        previous = current

    print("\n2. When does the advice settle down?")
    print("After each full batch of 100 sign-ups with results available, we check how")
    print("many of the same 100 reference profiles get a different send or skip decision.")
    print("We call the advice steady after three full batches in a row with at most")
    print("five changes each. We also check any final partial batch for renewed changes.")
    streak = 0
    steady_at = None
    last_seen = 0
    for seen, flips in checkpoints:
        print(f"  After {seen:,} new sign-ups, {flips} of {PANEL_SIZE} decisions changed.")
        if flips > MAX_FLIPS:
            streak = 0
            steady_at = None
        elif seen - last_seen == BATCH_SIZE:
            streak += 1
            if streak == STABLE_CHECKS:
                steady_at = seen
        last_seen = seen

    if steady_at is None:
        print(f"The advice was still changing too much at the end of this replay "
              f"to confirm stability after {len(signups):,} new sign-ups.")
    else:
        print(f"The advice met the stability rule after {steady_at:,} new sign-ups "
              "and stayed within it through the end of this replay.")


if __name__ == "__main__":
    main()
