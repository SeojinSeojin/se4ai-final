"""Replay sign-ups and check whether coupon advice settles as records accumulate."""

from random import Random

from demo_marketing_01_remember import RESPONSE, load_customers
from demo_marketing_02_guess import predict


STARTING_HISTORY = 400
PANEL_SIZE = 100
BATCH_SIZE = 200
MIN_RESPONSE = 0.25
STABLE_CHECKS = 3


def coupon_advice(history, signups, features):
    for chance in predict(history, signups, features, RESPONSE):
        yield chance >= MIN_RESPONSE, chance


def main():
    customers = list(enumerate(load_customers(), 1))
    Random(42).shuffle(customers)
    panel = [customer for _, customer in customers[:PANEL_SIZE]]
    history_end = PANEL_SIZE + STARTING_HISTORY
    history = [customer for _, customer in customers[PANEL_SIZE:history_end]]
    signups = customers[history_end:]
    features = (
        "AGE", "INCOME", "KIDHOME", "TEENHOME",
        *(field for field in panel[0] if field.startswith(("MARITAL_", "EDUCATION_"))),
    )

    print("1. Should we send each new sign-up a discount coupon?")
    print("This replay shuffles past records because sign-up order is unknown.")
    print("Send when at least 25% of similar past customers responded to a campaign.")
    print("That is a working cutoff for a limited budget. The CSV gives no coupon budget")
    print("or evidence of how much coupons increase sales or help retain customers.")
    print("We use only sign-up details for each decision. In this replay, the campaign")
    print("results for each batch become available before we score the next batch.")
    print()
    print("Sign-up   CSV data row   Similar customers who responded   Coupon")

    previous = tuple(send for send, _ in coupon_advice(history, panel, features))
    steady = 0
    checks = []
    for start in range(0, len(signups), BATCH_SIZE):
        batch = signups[start:start + BATCH_SIZE]
        profiles = [customer for _, customer in batch]
        for index, ((row, _), (send, chance)) in enumerate(
            zip(batch, coupon_advice(history, profiles, features)), start + 1
        ):
            print(f"{index:>7}   {row:>12}   {chance:>31.1%}   {'Send' if send else 'Skip'}")
        history.extend(profiles)
        current = tuple(send for send, _ in coupon_advice(history, panel, features))
        changed = sum(before != after for before, after in zip(previous, current))
        steady = 0 if changed else steady + 1
        checks.append((start + len(batch), changed))
        previous = current

    print("\n2. Have we seen enough sign-ups for the advice to settle?")
    print("After each batch we recheck the same 100 profiles, kept out of the history.")
    for seen, changed in checks:
        print(f"  After {seen:,} new sign-ups, {changed} of 100 coupon decisions changed.")
    print(f"We look for {STABLE_CHECKS} consecutive checks with zero changes.")
    if steady >= STABLE_CHECKS:
        first_confirmed = checks[len(checks) - steady + STABLE_CHECKS - 1][0]
        print(f"The advice met that rule after {first_confirmed:,} new sign-ups")
        print("and stayed steady through the end of this replay.")
    else:
        print(f"The advice hadn't settled by the end of this replay after {len(signups):,} new sign-ups.")


if __name__ == "__main__":
    main()
