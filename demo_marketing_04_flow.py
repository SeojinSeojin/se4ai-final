"""Replay sign-ups and track whether coupon advice settles as feedback arrives."""

from random import Random

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import SIGNUP, model


RESPONSE = "RESPONSE+"
MIN_CHANCE = 0.20
BATCH = 50
STABLE_CHECKS = 3
MAX_CHANGE = 0.05


def coupon_advice(predict, customer):
    chance = predict(customer)[0]
    return chance is not None and chance >= MIN_CHANCE, chance


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    response_at = header.index(RESPONSE)
    customers = [(line, row) for line, row in enumerate(source, start=2)
                 if row[response_at] in (0, 1)]
    Random(42).shuffle(customers)
    audit = [row for _, row in customers[:100]]
    stream = customers[100:500]
    history = [row for _, row in customers[500:]]
    if not audit or not stream or not history:
        print("There are too few recorded campaign replies to replay sign-ups.")
        return

    print("Should I send this new customer a discount coupon?")
    print("Send when the estimated chance of a campaign reply is at least "
          f"{MIN_CHANCE:.0%}. This is an assumed mailing cutoff.")
    print("The estimate uses age, income and children and teens at home.")
    print("Past campaign replies are a proxy for coupon interest. The records "
          "do not measure extra purchases or retention caused by a coupon.")
    print(f"This replay starts with {len(history):,} past campaign replies. "
          "Sign-ups are simulated from shuffled customer records.")
    print("The model updates every 50 sign-ups, once their replies are available.")

    predict = model(header, history, SIGNUP, (RESPONSE,))
    previous = [coupon_advice(predict, row)[0] for row in audit]
    streak = 0
    stable_at = None
    checks = []
    for start in range(0, len(stream), BATCH):
        batch = stream[start:start + BATCH]
        for number, (line, customer) in enumerate(batch, start=start + 1):
            send, chance = coupon_advice(predict, customer)
            decision = "Send coupon" if send else "Skip coupon"
            estimate = f"{chance:.0%} estimated reply chance" if chance is not None else "reply chance unknown"
            print(f"  Sign-up {number:3} (CSV row {line:4}) — {decision} ({estimate})")

        history.extend(row for _, row in batch)
        predict = model(header, history, SIGNUP, (RESPONSE,))
        current = [coupon_advice(predict, row)[0] for row in audit]
        changed = sum(before != after for before, after in zip(previous, current))
        seen = start + len(batch)
        checks.append((seen, changed))
        streak = streak + 1 if changed / len(audit) <= MAX_CHANGE else 0
        if streak == STABLE_CHECKS:
            stable_at = seen
        elif streak == 0:
            stable_at = None
        previous = current

    print("\nWhen does the mailing advice settle?")
    print(f"After each update, we compare send/skip advice on the same "
          f"{len(audit)} customers kept out of training.")
    print(f"We call the advice steady when at most {MAX_CHANGE:.0%} change "
          f"at each of {STABLE_CHECKS} updates in a row.")
    for seen, changed in checks:
        print(f"  After {seen:3} sign-ups with replies, {changed} of "
              f"{len(audit)} decisions changed.")
    if stable_at is None:
        print(f"The advice had yet to settle by the end of this {len(stream)}-sign-up replay.")
    else:
        print(f"Allow for about {stable_at} new sign-ups with replies. "
              "The advice met the stability rule at that point and held "
              "through the rest of this replay.")


if __name__ == "__main__":
    main()
