"""Replay coupon decisions and check their stability on fixed sign-up profiles."""

from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import SIGNUP, estimate


OUTCOMES = ("RESPONSE+", *CHANNELS, "CUSTOMER_DAYS+")
AUDIT_SIZE = 100
REPLAY_SIZE = 300
BATCH_SIZE = 50
AGREEMENT = 0.95
STREAK = 3


def coupon(names, history, customer, benchmarks):
    response, online, catalog, store, days = estimate(
        names, history, customer, SIGNUP, OUTCOMES
    )[0]
    purchases = online + catalog + store
    send = all(value >= cutoff for value, cutoff in
               zip((response, purchases, days), benchmarks))
    return send, response, purchases, days


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    indexed = list(enumerate(source, start=2))
    Random(42).shuffle(indexed)
    audit = [row for _, row in indexed[:AUDIT_SIZE]]
    replay = indexed[AUDIT_SIZE:AUDIT_SIZE + REPLAY_SIZE]
    targets = [names.index(name) for name in OUTCOMES]

    def has_outcomes(row):
        return all(row[at] != "?" for at in targets)

    history = [row for _, row in indexed[AUDIT_SIZE + REPLAY_SIZE:]
               if has_outcomes(row)]
    response, online, catalog, store, days = (
        mean(row[at] for row in history) for at in targets
    )
    benchmarks = response, online + catalog + store, days

    def audit_decisions():
        return [coupon(names, history, row, benchmarks)[0] for row in audit]

    print("Should we send a discount coupon to each new sign-up?")
    print(f"  Send when similar customers average at least {response:.1%} response,")
    print(f"  {benchmarks[1]:.1f} purchases and {days:,.0f} days as customers.")
    print("  These cutoffs are averages from the starting records.")
    print("  Estimates use age, income and household counts at sign-up.")
    print("  Recorded campaign response is a guide. The coupon's effect is unknown.")
    print("  This is a shuffled replay of old records. Each batch's later outcomes")
    print("  are added after its decisions to simulate learning as outcomes arrive.")
    print("  CSV line identifies the example customer. Days are recorded tenure.")

    previous = audit_decisions()
    streak = 0
    stable_at = None
    for start in range(0, len(replay), BATCH_SIZE):
        batch = replay[start:start + BATCH_SIZE]
        for line, row in batch:
            send, rate, purchases, tenure = coupon(names, history, row, benchmarks)
            decision = "Send coupon" if send else "Skip coupon"
            print(f"  CSV line {line:4d}  {decision:11}  "
                  f"{rate:5.1%} response, {purchases:4.1f} purchases, {tenure:,.0f} days")
        history.extend(row for _, row in batch if has_outcomes(row))
        current = audit_decisions()
        unchanged = sum(before == after for before, after in zip(previous, current))
        seen = start + len(batch)
        print(f"  After {seen} sign-ups, {unchanged}/{len(audit)} check profiles "
              "kept the same advice as at the previous check.")
        previous = current
        if unchanged / len(audit) >= AGREEMENT:
            streak += 1
            if streak == STREAK:
                stable_at = seen
        else:
            streak = 0
            stable_at = None

    print("\nHow many sign-ups until the advice settles?")
    print(f"  We call it settled after {STREAK} checks in a row with at least "
          f"{AGREEMENT:.0%} of decisions unchanged")
    print(f"  on the same {len(audit)} profiles kept out of training.")
    if stable_at is None:
        print(f"  Advice has yet to settle by that rule after {len(replay)} sign-ups.")
    else:
        print(f"  Advice met that rule after {stable_at} sign-ups in this replay"
              " and held through the last check.")


if __name__ == "__main__":
    main()
