"""Replay sign-ups and check how much the coupon advice changes."""

from pathlib import Path
from random import Random

import ezr
from demo_marketing_02_guess import SIGNUP, fit, predict


PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
BATCH_SIZE = 200
PANEL_SIZE = 80
MAX_CHANGES = 4
CONFIRMATIONS = 3


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    records = list(enumerate(source.rows, start=1))
    Random(42).shuffle(records)
    history = [row for _, row in records[:400]]
    calibration = records[400:480]
    panel = records[480:480 + PANEL_SIZE]
    stream = records[480 + PANEL_SIZE:]
    model = fit(source, history, SIGNUP, {*PURCHASES, RESPONSE, TENURE})

    # Keep the scoring scale and coupon cutoff fixed throughout the replay.
    columns = {col.txt: col.at for col in model.y}
    goals = ezr.Tbl([["Purchases+", RESPONSE, TENURE]])
    for row in history:
        counts = [row[columns[name]] for name in PURCHASES]
        response, tenure = (row[columns[name]] for name in (RESPONSE, TENURE))
        if "?" not in (*counts, response, tenure):
            ezr.addRow(goals, [sum(counts), response, tenure])

    def score(row):
        estimates = predict(model, row)
        if None in estimates.values():
            return None
        return 1 - ezr.ydist(goals, [sum(estimates[name] for name in PURCHASES),
                                    estimates[RESPONSE], estimates[TENURE]])

    scores = sorted(value for _, row in calibration if (value := score(row)) is not None)
    cutoff = scores[len(scores) * 4 // 5 - 1]

    def send_coupon(row):
        value = score(row)
        return value is not None and value > cutoff

    def panel_advice():
        return tuple(send_coupon(row) for _, row in panel)

    print("Should we send a discount coupon to each new sign-up?")
    print("We compare each sign-up with similar past customers using age, income,")
    print("and children and teens at home. Shopping, campaign response, and recorded")
    print("time as a customer get equal weight. Time as a customer is a proxy for staying.")
    print("We set the cutoff to send coupons to about 1 in 5 in an initial comparison group.")
    print("This file gives us a simulated sign-up order and past campaign results.")
    print("The results estimate who is promising. A coupon trial can measure extra sales.")
    print("Record numbers refer to CSV data rows, starting at 1.")

    checkpoints = [(0, panel_advice())]
    sent = 0
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for position, (record, row) in enumerate(batch, start=start + 1):
            send = send_coupon(row)
            sent += send
            action = "Send a coupon" if send else "Skip the coupon"
            print(f"Sign-up {position:>4} (record {record:>4}) — {action}")
        # Use outcomes only after issuing every recommendation in the batch.
        for _, row in batch:
            ezr.addRow(model, row)
        checkpoints.append((start + len(batch), panel_advice()))

    print(f"\nSend coupons to {sent:,} of {len(stream):,} replayed sign-ups ({sent / len(stream):.0%}).")
    print("\nWhen did the advice settle down?")
    print(f"After each group of up to {BATCH_SIZE} sign-ups, we rechecked the same")
    print(f"{PANEL_SIZE} customers, whose outcomes were kept out of training.")
    print(f"We call the advice steady when at most {MAX_CHANGES} decisions differ")
    print(f"from the current advice at each of the previous {CONFIRMATIONS} checks.")

    def changes(before, after):
        return sum(old != new for old, new in zip(before, after))

    for index in range(CONFIRMATIONS, len(checkpoints)):
        seen, advice = checkpoints[index]
        recent = checkpoints[index - CONFIRMATIONS:index]
        if all(changes(before, advice) <= MAX_CHANGES for _, before in recent):
            print(f"The advice first met that standard after {seen:,} new sign-ups.")
            later = checkpoints[index + 1:]
            if later:
                biggest = max(changes(advice, after) for _, after in later)
                print(f"At later checks, up to {biggest} of {PANEL_SIZE} decisions differed "
                      "from that advice.")
            break
    else:
        print(f"We did not confirm steady advice within {len(stream):,} new sign-ups.")


if __name__ == "__main__":
    main()
