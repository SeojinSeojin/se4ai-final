"""Replay historical customer profiles as a stream of new sign-ups."""
from random import Random
from statistics import median

from demo_marketing_01_remember import RESPONSE, TENURE, customers, purchases
from demo_marketing_02_guess import PROFILE, guess

TARGET = "campaign_and_loyalty"
MIN_CHANCE = 0.15
CHECK_EVERY = 50
STABLE_CHECKS = 3


def coupon(signup, history):
    chance, _ = guess(signup, history, PROFILE, TARGET)
    return chance, chance is not None and chance >= MIN_CHANCE


def main():
    records = list(customers())
    Random(42).shuffle(records)
    midpoint = len(records) // 2
    seed, panel, stream = (
        records[:midpoint], records[midpoint:midpoint + CHECK_EVERY],
        records[midpoint + CHECK_EVERY:],
    )

    typical_purchases = median(count for _, row in seed if (count := purchases(row)) is not None)
    typical_tenure = median(row[TENURE] for _, row in seed if row[TENURE] is not None)

    def with_outcome(row):
        count, tenure, response = purchases(row), row[TENURE], row[RESPONSE]
        outcome = None if None in (count, tenure, response) else int(
            response == 1 and count >= typical_purchases and tenure >= typical_tenure
        )
        return {**row, TARGET: outcome}

    history = [with_outcome(row) for _, row in seed]
    profiles = [{name: row.get(name) for name in PROFILE} for _, row in panel]

    def panel_advice():
        return [coupon(profile, history)[1] for profile in profiles]

    previous = panel_advice()
    streak = 0
    stable_at = None
    sent = 0

    print("1. Should I send this customer a discount coupon?")
    print("This replay uses shuffled historical records. Each recommendation uses only")
    print("income, age, and the numbers of children and teens at home.")
    print(f"Send if at least {MIN_CHANCE:.0%} of similar customers responded to the campaign,")
    print(f"made at least {typical_purchases:g} purchases and had at least {typical_tenure:g} days with us.")
    print("Those purchase and tenure cutoffs are medians from the starting records.")
    print("The estimate measures historical outcomes. A coupon's effect on them is unknown.")
    print()
    for number, (line, row) in enumerate(stream, 1):
        signup = {name: row.get(name) for name in PROFILE}
        chance, send = coupon(signup, history)
        sent += send
        estimate = f"{chance:.0%} estimated chance" if chance is not None else "no estimate available"
        action = "Send a coupon" if send else "Skip the coupon"
        print(f"Sign-up {number} (CSV line {line}) — {action} ({estimate}).")

        # In the replay, reveal the historical outcome after making the recommendation.
        history.append(with_outcome(row))
        if number % CHECK_EVERY == 0 or number == len(stream):
            current = panel_advice()
            if current == previous and number % CHECK_EVERY == 0:
                streak += 1
                if streak == STABLE_CHECKS:
                    stable_at = number
            elif current != previous:
                streak = 0
                stable_at = None
            previous = current

    print()
    print(f"Coupon recommendations: {sent:,} out of {len(stream):,} sign-ups.")
    print()
    print("2. When did the advice settle?")
    print(f"We rechecked the same {len(profiles)} reserved profiles every {CHECK_EVERY} sign-ups")
    print(f"and at the end. We looked for {STABLE_CHECKS} full checks in a row with zero changes,")
    print("followed by zero changes at any remaining check.")
    if stable_at is None:
        print(f"The advice had yet to settle by {len(stream):,} sign-ups under this rule.")
    else:
        print(f"The advice met that rule after {stable_at:,} new sign-ups in this replay.")
    print("In live use, a sign-up can improve the advice once its shopping, response")
    print("and tenure outcomes are available.")


if __name__ == "__main__":
    main()
