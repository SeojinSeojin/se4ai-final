"""Replay historical sign-ups and check when coupon advice settles."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import SIGNUP_FIELDS, predict


PURCHASES = ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
TARGETS = ("RESPONSE+", *PURCHASES, "CUSTOMER_DAYS+")
INITIAL_HISTORY = 200
CHECK_EVERY = 200
UNCHANGED_CHECKS = 3
RESPONSE_THRESHOLD = 0.25


def coupon_advice(names, history, customer, inputs, purchase_cutoff, tenure_cutoff):
    """Return the decision and supporting estimates for one sign-up."""
    estimates, _ = predict(names, history, customer, inputs, TARGETS)
    response, *purchases, days = estimates
    send = (
        response >= RESPONSE_THRESHOLD
        and sum(purchases) >= purchase_cutoff
        and days >= tenure_cutoff
    )
    return send, response, sum(purchases), days


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    targets = [source.names.index(name) for name in TARGETS]
    records = list(enumerate(source.rows, start=1))
    Random(42).shuffle(records)
    signups, records = records[:30], records[30:]
    history = [row for _, row in records if all(row[i] != "?" for i in targets)]
    inputs = SIGNUP_FIELDS | {
        name for name in source.names if name.startswith(("MARITAL_", "EDUCATION_"))
    }

    if len(history) < INITIAL_HISTORY:
        print("Too few customers with recorded outcomes to give coupon advice.")
        return

    # Keep the business cutoffs fixed so changes reflect new training data.
    seed = history[:INITIAL_HISTORY]
    _, *channels, tenure = targets
    purchase_cutoff = median(sum(row[i] for i in channels) for row in seed)
    tenure_cutoff = median(row[tenure] for row in seed)

    print("Should we send a discount coupon?")
    print("These 30 sample sign-ups are separate from the customers used to learn.")
    print("Record numbers count customer rows from 1, excluding the header.")
    print(f"Send when at least {RESPONSE_THRESHOLD:.0%} of similar customers accepted "
          "the past offer and their average purchases and tenure meet our starting benchmarks.")
    print(f"Starting benchmarks are {purchase_cutoff:g} purchases and {tenure_cutoff:g} "
          "days as a customer, the medians in the first 200 learning records.")
    print("Recorded tenure is an indicator for staying. Past offer acceptance is "
          "an estimate of interest, and coupon impact would require a campaign test.")

    previous = None
    unchanged = 0
    settled_at = None
    checkpoints = list(range(INITIAL_HISTORY, len(history), CHECK_EVERY)) + [len(history)]
    changes = []
    for size in checkpoints:
        training = history[:size]
        decisions = [
            coupon_advice(source.names, training, row, inputs, purchase_cutoff, tenure_cutoff)
            for _, row in signups
        ]
        advice = [send for send, *_ in decisions]
        if previous is not None:
            changed = sum(before != after for before, after in zip(previous, advice))
            changes.append((size - INITIAL_HISTORY, changed))
            if changed:
                unchanged = 0
                settled_at = None
            else:
                unchanged += 1
                if unchanged == UNCHANGED_CHECKS:
                    settled_at = size - INITIAL_HISTORY
        previous = advice

    print(f"\nCoupon advice after learning from {len(history):,} customers")
    for (record, _), (send, response, purchases, days) in zip(signups, decisions):
        action = "Send coupon" if send else "Skip coupon"
        print(f"  Record {record:>4}  {action:<11}  {response:>4.0%} accepted the past offer, "
              f"{purchases:.1f} purchases and {days:,.0f} days on average among similar customers.")

    print("\nWhen does the coupon advice settle?")
    print("Starting with 200 customers, we replay sign-ups in shuffled order and "
          "add them once their outcomes are available.")
    for added, changed in changes:
        print(f"  {added:>5,} additional customer records  {changed} of 30 decisions changed")
    print("We count advice as settled after three consecutive checks with zero changes.")
    if settled_at is None:
        print(f"Advice did not settle by this rule after {len(history) - INITIAL_HISTORY:,} "
              "additional customers.")
    else:
        print(f"Advice settled after {settled_at:,} additional customers and held through "
              "the last check in this replay.")


if __name__ == "__main__":
    main()
