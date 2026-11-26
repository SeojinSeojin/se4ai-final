"""Replay sign-ups and check whether coupon recommendations settle."""

from random import Random

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import SIGNUP_FEATURES, guess


INITIAL_HISTORY = 400
PANEL_SIZE = 100
CHECK_EVERY = 100
MIN_RESPONSE = 0.25
MAX_CHANGES = 5
STABLE_CHECKS = 3


def coupon_advice(profile, history):
    chance, _ = guess(profile, history, SIGNUP_FEATURES, RESPONSE)
    return chance is not None and chance >= MIN_RESPONSE, chance


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    panel = customers[:PANEL_SIZE]
    history = [row for _, row in customers[PANEL_SIZE:PANEL_SIZE + INITIAL_HISTORY]]
    signups = customers[PANEL_SIZE + INITIAL_HISTORY:]

    def panel_decisions():
        return [coupon_advice(profile, history)[0] for _, profile in panel]

    print("Should I send a discount coupon to each new sign-up?")
    print("Send when at least 25% of similar past customers responded to the recorded campaign.")
    print("The 25% is a working cutoff for limited outreach. The estimate measures campaign")
    print("response. Extra sales and retention from sending a coupon are unknown.")
    print("This replay shuffles historical records. Each decision uses only age, income and")
    print("children at home, and the sign-up's recorded outcome joins the history afterward.")
    print()

    previous = panel_decisions()
    checks = []
    for seen, (record, profile) in enumerate(signups, start=1):
        send, chance = coupon_advice(profile, history)
        action = "Send coupon" if send else "Skip coupon"
        estimate = f"{chance:.0%} responded" if chance is not None else "no response history"
        print(f"  Sign-up {seen:,} (CSV record {record:,}) — {action} ({estimate})")
        history.append(profile)

        if seen % CHECK_EVERY == 0:
            current = panel_decisions()
            checks.append((seen, sum(old != new for old, new in zip(previous, current))))
            previous = current

    print("\nWhen does the advice settle down?")
    print(f"Every {CHECK_EVERY} sign-ups, we recheck the same {PANEL_SIZE} held-out profiles.")
    print(f"Advice is steady enough when at most {MAX_CHANGES} decisions change per check")
    print(f"for {STABLE_CHECKS} checks in a row. The panel stays out of the learning history.")
    steady = 0
    confirmed_at = None
    for seen, changed in checks:
        print(f"  After {seen:>5,} new sign-ups, {changed:>2} of {PANEL_SIZE} decisions changed.")
        steady = steady + 1 if changed <= MAX_CHANGES else 0
        if steady == STABLE_CHECKS:
            confirmed_at = seen
        elif steady == 0:
            confirmed_at = None

    if confirmed_at is None:
        print("The advice had yet to settle by the last check.")
    else:
        print(f"The advice first met the rule for its current steady stretch after "
              f"{confirmed_at:,} new sign-ups and stayed within the limit through "
              f"the last check at {checks[-1][0]:,}.")
    print(f"The replay started with {INITIAL_HISTORY} past customers.")


if __name__ == "__main__":
    main()
