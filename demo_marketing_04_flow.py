"""Replay sign-ups and check how coupon decisions change as outcomes accumulate."""

from random import Random

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import SIGNUP_FIELDS, estimate_from

BATCH_SIZE = 200
CHECK_SIZE = 40
SEND_THRESHOLD = 0.25
STABLE_CHECKS = 3
MAX_CHANGES = 2


def coupon_advice(predict, signup):
    """Use only information that could be available when someone signs up."""
    chance, = predict({field: signup.get(field) for field in SIGNUP_FIELDS})
    return chance >= SEND_THRESHOLD, chance


def main():
    records = list(read_customers())
    Random(42).shuffle(records)
    check_profiles = records[:CHECK_SIZE]
    history = records[CHECK_SIZE:CHECK_SIZE + BATCH_SIZE]
    stream = records[CHECK_SIZE + BATCH_SIZE:]

    print("Should I send this new customer a coupon?")
    print("Send when at least 25% of similar past customers responded to the campaign.")
    print("This is an assumed cutoff for a tight budget. It uses age, income and")
    print("children or teens at home. Coupon impact and future retention are unknown.")
    print("The demo replays historical records in shuffled order. CSV row 1 is the header.")
    print("We start with 200 past customers and update after each group of sign-ups")
    print("once their campaign outcomes are available. Each decision comes before that update.")

    predict = estimate_from(history, SIGNUP_FIELDS, (RESPONSE,))
    starting_advice = [coupon_advice(predict, signup)[0] for _, signup in check_profiles]
    stable_since = None
    first_steady = None
    stable_checks = 0
    checks = []
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for row, signup in batch:
            send, chance = coupon_advice(predict, signup)
            action = "Send coupon" if send else "Skip coupon"
            print(f"CSV row {row:>4}  {action:<11}  ({chance:.0%} past response)")

        history.extend(batch)
        predict = estimate_from(history, SIGNUP_FIELDS, (RESPONSE,))
        current = [coupon_advice(predict, signup)[0] for _, signup in check_profiles]
        changed = sum(before != after for before, after in zip(starting_advice, current))
        seen = start + len(batch)
        checks.append((seen, changed))
        if changed <= MAX_CHANGES:
            stable_checks += 1
            if stable_checks == STABLE_CHECKS:
                stable_since = seen
                if first_steady is None:
                    first_steady = seen
        else:
            starting_advice = current
            stable_checks = 0
            stable_since = None

    print("\nWhen does the advice settle down?")
    print("After each update we check the same 40 customers kept out of training.")
    print("We call the advice steady when at least 38 of 40 decisions agree with")
    print("a common starting point for three updates in a row. A larger shift resets the check.")
    for seen, changed in checks:
        print(f"After {seen:,} new sign-ups, {changed} of 40 decisions differed from the starting point.")
    if stable_since is None:
        if first_steady is not None:
            print(f"Advice first met the steady rule after {first_steady:,} sign-ups, then shifted again.")
        print(f"Advice had yet to settle by the end of this replay ({len(stream):,} new sign-ups).")
    else:
        print(f"Advice settled after {stable_since:,} new sign-ups and stayed within")
        print("that range through the end of this replay.")


if __name__ == "__main__":
    main()
