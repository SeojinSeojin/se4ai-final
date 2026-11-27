"""Replay customer sign-ups and track changes in coupon advice."""

from random import Random

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import RESPONSE, SIGNUP, make_predictor


COUPON_THRESHOLD = 0.25
BATCH_SIZE = 100
MAX_CHANGE = 0.05
STABLE_CHECKS = 3


def coupon_advice(predict, customer):
    chance = predict(customer)
    return chance >= COUPON_THRESHOLD, chance


def main():
    customers = [row for row in read_customers() if row[RESPONSE] is not None]
    Random(42).shuffle(customers)
    reference, history, signups = customers[:200], customers[200:600], customers[600:]
    predict = make_predictor(history, SIGNUP, RESPONSE)
    previous = [coupon_advice(predict, row)[0] for row in reference]
    checks = []

    print("Should we send each new sign-up a discount coupon?")
    print("In this replay of past records, send when the estimated chance of a campaign")
    print(f"response is at least {COUPON_THRESHOLD:.0%}. This is a trial cutoff for limited outreach.")
    print("Estimates use age, income, and children and teens at home.")
    print("They estimate response to past campaigns. Extra sales and retention from")
    print("sending a coupon would need to be measured separately.")
    print("Record numbers refer to data rows, excluding the header.")

    sent = 0
    for start in range(0, len(signups), BATCH_SIZE):
        batch = signups[start:start + BATCH_SIZE]
        for row in batch:
            send, chance = coupon_advice(predict, row)
            sent += send
            action = "Send a coupon" if send else "Skip the coupon"
            print(f"Record {row['record']:>4} | {action} | {chance:.0%} estimated response")

        # Learn only after scoring the batch, once its responses are available.
        history.extend(batch)
        predict = make_predictor(history, SIGNUP, RESPONSE)
        current = [coupon_advice(predict, row)[0] for row in reference]
        changed = sum(before != after for before, after in zip(previous, current))
        checks.append((start + len(batch), changed / len(reference)))
        previous = current

    print(f"Coupons recommended for {sent:,} of {len(signups):,} replayed sign-ups.")
    print("\nWhen does the advice settle down?")
    print(f"After each group of up to {BATCH_SIZE} sign-ups, we add their known responses")
    print(f"and compare advice on the same {len(reference)} separate customer profiles.")
    print(f"We call the advice steady once at most {MAX_CHANGE:.0%} of decisions change")
    print(f"at each of {STABLE_CHECKS} consecutive checks.")
    stable = 0
    confirmed_at = None
    for seen, change in checks:
        print(f"After {seen:>5,} new sign-ups with known responses | {change:5.1%} changed")
        stable = stable + 1 if change <= MAX_CHANGE else 0
        if stable == STABLE_CHECKS:
            confirmed_at = seen
        elif stable == 0:
            confirmed_at = None

    if confirmed_at is None:
        print(f"We haven't seen enough to call the advice steady after {len(signups):,} sign-ups.")
    else:
        print(f"The advice met the stability rule after {confirmed_at:,} new sign-ups")
        print("with known responses and stayed within the limit through the end of the replay.")


if __name__ == "__main__":
    main()
