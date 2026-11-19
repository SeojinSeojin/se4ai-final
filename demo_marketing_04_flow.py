"""Replay sign-ups and check how coupon recommendations change with more data."""

from pathlib import Path
from random import Random

import ezr
from demo_marketing_02_guess import SIGNUP, predictions


TARGET = "RESPONSE+"
CUTOFF = .25
STARTER = 200
PANEL = 100
BATCH = 100
AGREEMENT = .95
CHECKS = 3


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    panel, train, arrivals = (records[:PANEL], records[PANEL:PANEL + STARTER],
                              records[PANEL + STARTER:])

    print("Should we send this new customer a coupon?")
    print("Send if at least 25% of similar past customers said yes to the last "
          "campaign. That cutoff is a starting assumption for a limited budget.")
    print("We use age, income, and the numbers of children and teens at home. "
          "Past campaign response gives us a starting point. A coupon trial "
          "would show whether sending one increases purchases or retention.")
    print(f"This replay shuffles historical records and starts with {STARTER} "
          f"past customers. We update the advice when campaign results arrive "
          f"for each group of up to {BATCH} sign-ups.")
    print("Record | Coupon advice | Similar customers who said yes")

    def panel_advice():
        return [score >= CUTOFF for _, _, score in
                predictions(names, train, panel, SIGNUP, TARGET)]

    snapshots = [(0, panel_advice())]
    for start in range(0, len(arrivals), BATCH):
        batch = arrivals[start:start + BATCH]
        for record, _, score in predictions(names, train, batch, SIGNUP, TARGET):
            action = "Send" if score >= CUTOFF else "Skip"
            print(f"{record:>6} | {action:<13} | {score:.0%}")
        train.extend(batch)
        snapshots.append((start + len(batch), panel_advice()))

    print("\nWhen does the coupon advice settle down?")
    print(f"We kept the same {PANEL} customers out of training and compared "
          "their advice at each update with the advice after the full replay.")
    print("New sign-ups with results | Decisions matching the final advice")
    final_advice = snapshots[-1][1]
    agreements = []
    for seen, advice in snapshots:
        matches = sum(before == after for before, after in zip(advice, final_advice))
        agreement = matches / len(panel)
        agreements.append((seen, agreement))
        print(f"{seen:>25,} | {agreement:>5.0%}")

    # Find the start of the final uninterrupted run of qualifying checks.
    stable = []
    for seen, agreement in agreements:
        if agreement < AGREEMENT:
            stable.clear()
        else:
            stable.append(seen)
    print(f"We call the advice settled when at least {AGREEMENT:.0%} of decisions "
          f"match the final advice for {CHECKS} or more updates through the end.")
    if len(stable) >= CHECKS:
        print(f"In this replay, the advice settled after {stable[0]:,} new "
              f"sign-ups had campaign results, beyond the {STARTER} starter records.")
    else:
        print(f"The advice had yet to meet that mark after {len(arrivals):,} "
              "new sign-ups. This replay gives us no reliable stopping count.")


if __name__ == "__main__":
    main()
