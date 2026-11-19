"""Replay new sign-ups and check whether coupon decisions settle."""

from random import Random
from statistics import median

from demo_marketing_01_remember import CHANNELS, purchase_count, read_customers
from demo_marketing_02_guess import RESPONSE, SIGNUP, estimate


BATCH = 50
PANEL_SIZE = 50
REPLAY_SIZE = 400
SEND_THRESHOLD = 0.24
STABLE_CHECKS = 3
TENURE = "CUSTOMER_DAYS+"
OUTCOME = "coupon_priority"


def observed_outcomes(records):
    for _, row in records:
        if row[RESPONSE] in (0, 1) and all(
            row[name] is not None for name in (*CHANNELS, TENURE)
        ):
            yield row


def main():
    records = list(read_customers())
    Random(42).shuffle(records)
    panel = records[:PANEL_SIZE]
    replay = records[PANEL_SIZE:PANEL_SIZE + REPLAY_SIZE]
    history = list(observed_outcomes(records[PANEL_SIZE + REPLAY_SIZE:]))
    if not history or not panel or not replay:
        print("There are too few records to advise on coupons or check when advice settles.")
        return

    purchases = median(purchase_count(row) for row in history)
    tenure = median(row[TENURE] for row in history)

    def label(row):
        priority = row[RESPONSE] == 1 and purchase_count(row) >= purchases and row[TENURE] >= tenure
        return dict(row, **{OUTCOME: int(priority)})

    training = [label(row) for row in history]

    def send_coupon(row):
        return estimate(training, row, SIGNUP, OUTCOME) >= SEND_THRESHOLD

    print("1. Should we send a coupon to each new sign-up?")
    print(f"Replaying {len(replay)} sign-ups from past records. Decisions use only age, income, "
          "and the numbers of children and teens at home.")
    print(f"Send when at least {SEND_THRESHOLD:.0%} of similar past customers responded "
          f"and recorded at least {purchases:g} purchases and {tenure:g} days as a customer.")
    print("The cutoff is a targeting rule for a limited budget. Recorded tenure is a proxy "
          "for staying, and these records cannot measure extra sales caused by a coupon.")

    previous = [send_coupon(row) for _, row in panel]
    streak = 0
    checkpoint_changes = []
    for start in range(0, len(replay), BATCH):
        batch = replay[start:start + BATCH]
        for number, (line, row) in enumerate(batch, start + 1):
            advice = "Send a coupon" if send_coupon(row) else "Skip the coupon"
            print(f"  Sign-up {number:>3} (CSV line {line:>4}) — {advice}")

        # In this replay, the batch's later outcomes become available together.
        training.extend(label(row) for row in observed_outcomes(batch))
        if len(batch) == BATCH:
            current = [send_coupon(row) for _, row in panel]
            changes = sum(before != after for before, after in zip(previous, current))
            checkpoint_changes.append((start + BATCH, changes))
            streak = 0 if changes else streak + 1
            previous = current

    print("\n2. When does the advice settle?")
    print(f"Every {BATCH} sign-ups, once their later outcomes are available in the replay, "
          f"we recheck the same {len(panel)} separate customer profiles.")
    for count, changes in checkpoint_changes:
        print(f"  After {count:>3} sign-ups, {changes} coupon decisions changed.")
    if streak >= STABLE_CHECKS:
        settled_at = checkpoint_changes[-streak + STABLE_CHECKS - 1][0]
        print(f"After {settled_at} sign-ups, advice had gone {STABLE_CHECKS} checks "
              "without a change and held through the last check.")
    else:
        print(f"Advice has yet to settle. The latest checks have fewer than {STABLE_CHECKS} "
              "consecutive rounds with zero changes.")
    print("This check measures consistency on those profiles during the replay.")


if __name__ == "__main__":
    main()
