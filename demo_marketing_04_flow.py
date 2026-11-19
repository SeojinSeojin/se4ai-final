"""Replay customer sign-ups and check how often coupon advice changes."""

import argparse
from random import Random
from statistics import median

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE, SIGNUP, forecasts

TENURE = "CUSTOMER_DAYS+"
OUTCOMES = (*CHANNELS, TENURE, RESPONSE)
MIN_RESPONSE = 0.20
SEED_SIZE = 200
BATCH_SIZE = 200
AUDIT_SIZE = 100
MAX_CHANGES = 5
STABLE_CHECKS = 3


def recommendations(source, training, signups, purchase_floor, tenure_floor):
    for *channels, tenure, response in forecasts(source, training, signups, SIGNUP, OUTCOMES):
        purchases = sum(channels)
        send = (response >= MIN_RESPONSE and purchases >= purchase_floor
                and tenure >= tenure_floor)
        yield send, purchases, tenure, response


def print_advice(label, result):
    send, purchases, tenure, response = result
    action = "Send a coupon" if send else "Skip the coupon"
    print(f"  {label} — {action}. Similar customers averaged {purchases:.1f} purchases "
          f"and {tenure:,.0f} days as customers. {response:.0%} responded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, metavar=("INCOME", "AGE", "KIDS", "TEENS"),
                        type=float, help="score one sign-up using all available history")
    args = parser.parse_args()

    source = ezr.Tbl(ezr.csv(str(DATA)))
    rows = source.rows.copy()
    Random(42).shuffle(rows)
    audit, history = rows[:AUDIT_SIZE], rows[AUDIT_SIZE:]
    seed = history[:SEED_SIZE]
    column = source.names.index
    channels = [column(name) for name in CHANNELS]
    tenure_at = column(TENURE)
    purchase_floor = median(sum(row[at] for at in channels) for row in seed
                            if all(row[at] != "?" for at in channels))
    tenure_floor = median(row[tenure_at] for row in seed if row[tenure_at] != "?")

    def advise(training, signups):
        return recommendations(source, training, signups, purchase_floor, tenure_floor)

    print("Should I send a coupon to this new customer?")
    print(f"  Send when at least {MIN_RESPONSE:.0%} of similar customers responded and "
          f"they averaged at least {purchase_floor:g} purchases and {tenure_floor:,g} days "
          "as customers.")
    print("  The purchase and tenure targets are the starting group's medians. "
          "The response target is a budget assumption.")
    print("  Advice uses income, age, and the numbers of children and teens at home.")
    if args.signup is not None:
        signup = ["?"] * len(source.names)
        for name, value in zip(SIGNUP, args.signup):
            signup[column(name)] = value
        print_advice("Your sign-up", next(advise(rows, [signup])))
        return

    examples = list(advise(history, audit))
    for action in (True, False):
        example = next(((index, result) for index, result in enumerate(examples, start=1)
                        if result[0] == action), None)
        if example is not None:
            index, result = example
            print_advice(f"Example sign-up {index}", result)
    print("  Recorded campaign response and tenure are clues. The records cannot show "
          "whether a coupon will cause a purchase or make someone stay longer.")

    print("\nHow many sign-ups before the advice settles?")
    print(f"  Starting with {SEED_SIZE} historical customers, we replayed the rest in "
          "random order, adding each batch once its outcomes were available.")
    print(f"  We rechecked the same {AUDIT_SIZE} separate sign-ups each time. "
          f"Advice counts as settled after {STABLE_CHECKS} checks in a row with "
          f"at most {MAX_CHANGES} changes per check.")
    remaining = len(history) - SEED_SIZE
    previous = [result[0] for result in advise(seed, audit)]
    streak = 0
    settled_at = None
    for end in range(BATCH_SIZE, remaining + BATCH_SIZE, BATCH_SIZE):
        added = min(end, remaining)
        results = examples if added == remaining else advise(history[:SEED_SIZE + added], audit)
        current = [result[0] for result in results]
        changes = sum(before != after for before, after in zip(previous, current))
        print(f"  After {added:>5,} more sign-ups, advice changed for {changes:>2} "
              f"and {sum(current):>2} would get coupons.")
        streak = streak + 1 if changes <= MAX_CHANGES else 0
        if streak == STABLE_CHECKS:
            settled_at = added
        elif streak == 0:
            settled_at = None
        previous = current
    if settled_at is None:
        print(f"  The advice had yet to settle by {remaining:,} additional sign-ups.")
    else:
        print(f"  The advice met this test after {settled_at:,} additional sign-ups "
              "and stayed within the limit through the end of the replay.")
    print(f"  At the final check, advice still changed for {changes} of the {AUDIT_SIZE} sign-ups.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
