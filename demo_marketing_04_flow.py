"""Replay historical profiles as new sign-ups and track coupon advice."""

from random import Random

import ezr
from demo_marketing_02_guess import DATA, PROFILE, estimate


RESPONSE = "RESPONSE+"
SEND_AT = 0.25
PANEL_SIZE = 40
START = 400
BATCH = 200
STABLE_CHECKS = 3


def advice(header, history, customer):
    rate, = estimate(header, history, customer, PROFILE, (RESPONSE,))
    return rate is not None and rate >= SEND_AT, rate


def main():
    source = ezr.csv(DATA)
    header = next(source)
    records = list(enumerate(source, start=2))
    Random(42).shuffle(records)
    signups = records[:PANEL_SIZE]
    response_at = header.index(RESPONSE)
    history = [row for _, row in records[PANEL_SIZE:] if row[response_at] in (0, 1)]
    sizes = list(range(START, len(history), BATCH)) + [len(history)]

    print("Coupon advice for new sign-ups")
    print(f"Send when at least {SEND_AT:.0%} of up to 50 comparable customers responded to the "
          "last campaign. This is an example cutoff for a limited budget.")
    print("The demo replays historical profiles using only age, income and children "
          "at home. Past response is a guide to whom to contact. A coupon test would "
          "measure whether the offer changes buying or retention.")

    print("\nWhen does the advice settle down?")
    print(f"We check the same {len(signups)} sign-up profiles against batches of "
          f"{BATCH} more recorded outcomes, with a final check on any remainder. "
          f"Look for {STABLE_CHECKS} checks in a row with no changes.")
    previous = None
    unchanged = 0
    stable_at = None
    for size in sizes:
        known = history[:size]
        results = [advice(header, known, customer) for _, customer in signups]
        decisions = [send for send, _ in results]
        if previous is None:
            print(f"  {size:,} recorded outcomes: first check")
        else:
            changes = sum(a != b for a, b in zip(previous, decisions))
            print(f"  {size:,} recorded outcomes: {changes} of {len(signups)} decisions changed")
            unchanged = 0 if changes else unchanged + 1
            if changes:
                if stable_at is not None:
                    print(f"  Advice had settled at {stable_at:,} outcomes, then changed.")
                stable_at = None
            elif unchanged == STABLE_CHECKS:
                stable_at = size
        previous = decisions

    if stable_at is None:
        print("Keep checking. The latest advice has yet to pass the stability rule.")
    else:
        print(f"The advice passed the stability rule at {stable_at:,} recorded outcomes "
              "and held through the end of this replay.")

    print("\nWhat to do for each example sign-up using all available outcomes")
    for (line, _), (send, rate) in zip(signups, results):
        action = "Send a coupon" if send else "Skip the coupon"
        detail = "response estimate unavailable" if rate is None else f"{rate:.0%} responded"
        print(f"  CSV line {line}: {action} ({detail})")


if __name__ == "__main__":
    main()
