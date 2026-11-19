"""Replay historical sign-ups and check when coupon recommendations settle."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_01_remember import CHANNELS
from demo_marketing_02_guess import SIGNUP_FIELDS, guess


OUTCOMES = ("RESPONSE+", *CHANNELS, "CUSTOMER_DAYS+")
RESPONSE_FLOOR = 0.20
BATCH_SIZE = 200
UNCHANGED_CHECKS = 3


class CouponPolicy:
    def __init__(self, names, history):
        self.names = names
        self.history = list(history)
        channels = [names.index(name) for name in CHANNELS]
        tenure = names.index("CUSTOMER_DAYS+")
        self.purchase_floor = median(
            sum(row[at] for at in channels)
            for row in history if all(row[at] != "?" for at in channels)
        )
        self.tenure_floor = median(row[tenure] for row in history if row[tenure] != "?")

    def advise(self, signup):
        """Return the coupon decision and the estimates behind it."""
        estimates, count = guess(
            self.names, self.history, signup, SIGNUP_FIELDS, OUTCOMES
        )
        if not count:
            return False, None
        response, online, catalog, store, tenure = (
            estimates[at] for at in range(len(SIGNUP_FIELDS), len(SIGNUP_FIELDS) + len(OUTCOMES))
        )
        purchases = online + catalog + store
        send = (round(response, 10) >= RESPONSE_FLOOR and purchases >= self.purchase_floor
                and tenure >= self.tenure_floor)
        return send, (response, purchases, tenure)


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    records = list(enumerate(source, start=2))
    Random(1).shuffle(records)
    examples, probes, seed, arrivals = (
        records[:5], records[5:35], records[35:235], records[235:]
    )
    policy = CouponPolicy(names, [row for _, row in seed])

    print("Should I send this new customer a discount coupon?")
    print("  At sign-up I use income, age, and the number of children and teens at home.")
    print(f"  Send if at least {RESPONSE_FLOOR:.0%} of similar customers accepted the recorded "
          f"campaign and they averaged at least {policy.purchase_floor:g} purchases and "
          f"{policy.tenure_floor:,.1f} days as a customer. The purchase and tenure cutoffs "
          "are the medians in the starting history.")
    print("  These cutoffs screen for promising customers. Recorded campaign acceptance "
          "and time as a customer are stand-ins for coupon response and retention.")

    print("\nWhen does the advice stop changing?")
    print(f"  I start with {len(seed)} historical customers and replay the others in shuffled "
          f"order. Every {BATCH_SIZE} arrivals, and at the end, I check the same "
          f"{len(probes)} held-out profiles.")
    print("  The replay adds each batch with its recorded outcomes. In practice, add those "
          "records once their outcomes have had time to come in.")
    previous = [policy.advise(row)[0] for _, row in probes]
    print(f"  With the starting history, {sum(previous)} of {len(probes)} would get a coupon.")
    unchanged = streak_start = seen = 0
    for start in range(0, len(arrivals), BATCH_SIZE):
        batch = arrivals[start:start + BATCH_SIZE]
        policy.history.extend(row for _, row in batch)
        current = [policy.advise(row)[0] for _, row in probes]
        changes = sum(before != after for before, after in zip(previous, current))
        if changes:
            unchanged = 0
        else:
            if unchanged == 0:
                streak_start = seen
            unchanged += 1
        seen += len(batch)
        print(f"  After {seen:,} new sign-ups, {changes} of {len(probes)} decisions changed "
              f"since the previous check. {sum(current)} would get a coupon.")
        previous = current

    if unchanged >= UNCHANGED_CHECKS:
        print(f"  Advice held steady on these profiles from {streak_start:,} new sign-ups "
              f"through the end of the replay. That met the rule of "
              f"{UNCHANGED_CHECKS} consecutive checks without a change.")
    else:
        print(f"  I haven't seen enough yet. After {seen:,} new sign-ups, the advice fell "
              f"short of {UNCHANGED_CHECKS} consecutive checks without a change "
              f"at the end of the replay.")

    qualifying = next((record for record, send in zip(probes, previous) if send), None)
    if qualifying:
        examples.append(qualifying)
    print("\nCoupon advice for example sign-ups with the latest history")
    for line, row in examples:
        send, estimates = policy.advise(row)
        if estimates is None:
            print(f"  CSV line {line:,}. Skip for now. No comparable outcomes are available.")
            continue
        response, purchases, tenure = estimates
        action = "Send a coupon" if send else "Skip the coupon"
        print(f"  CSV line {line:,}. {action}. Similar customers had {response:.0%} campaign "
              f"acceptance, averaged {purchases:.1f} purchases and stayed "
              f"{tenure:,.0f} days on average.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
