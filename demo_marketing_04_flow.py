"""Replay sign-ups and track whether coupon recommendations settle down."""

from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import RESPONSE, SIGNUP, predict_from_neighbors

BATCH_SIZE = 100
PANEL_SIZE = 100
COUPON_SHARE = 0.20
STABLE_CHECKS = 3
MAX_CHANGED = 5


def coupon_policy(history, panel):
    predict = predict_from_neighbors(history, SIGNUP, (RESPONSE,))
    scores = [predict(row)[0] for _, row in panel]
    cutoff = sorted(scores)[-int(len(panel) * COUPON_SHARE) - 1]

    def advise(row):
        # Keep customers tied at the budget boundary off the paid list.
        score = predict(row)[0]
        return score > cutoff, score

    return advise, [score > cutoff for score in scores]


def main():
    customers = list(load_customers())
    Random(42).shuffle(customers)
    panel = customers[:PANEL_SIZE]
    seed = customers[PANEL_SIZE:PANEL_SIZE + BATCH_SIZE]
    stream = customers[PANEL_SIZE + BATCH_SIZE:]
    if not stream:
        print("There are too few customer records to replay coupon advice and check stability.")
        return
    history = [row for _, row in seed if RESPONSE in row]
    if not history:
        print("There are no known campaign responses in the starting group.")
        return

    print("Should I send a coupon to each new sign-up?")
    print("This demo replays past customers in shuffled order. It starts with 100 earlier")
    print("customer records and uses age, income and children or teens at home for advice.")
    print("The budget rule aims for up to 20% of sign-ups on a fixed sample. Customers")
    print("tied at the cutoff are skipped. Scores estimate past campaign response.")
    print("The records do not measure extra purchases or retention caused by a coupon.")

    advise, previous = coupon_policy(history, panel)
    checks = []
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for number, (record, row) in enumerate(batch, start + 1):
            send, score = advise(row)
            action = "Send a coupon" if send else "Skip the coupon"
            print(f"Sign-up {number:,} (CSV record {record:,}) — {action}. "
                  f"Estimated response {score:.0%}.")

        # A batch's responses become available only after all its decisions.
        history.extend(row for _, row in batch if RESPONSE in row)
        advise, current = coupon_policy(history, panel)
        changed = sum(before != after for before, after in zip(previous, current))
        checks.append((start + len(batch), changed, len(batch) == BATCH_SIZE))
        previous = current

    print("\nWhen does the advice settle down?")
    print("After each batch we score the same 100 customers, kept out of training.")
    print(f"We look for {STABLE_CHECKS} full batches in a row with at most {MAX_CHANGED} "
          "recommendations\nchanging per check, and require that all later checks stay within that limit.")
    streak = 0
    settled_at = None
    for seen, changed, full_batch in checks:
        if changed > MAX_CHANGED:
            streak = 0
            settled_at = None
        elif full_batch:
            streak += 1
            if streak == STABLE_CHECKS:
                settled_at = seen

    if settled_at is None:
        print(f"The advice did not settle by this rule within {len(stream):,} new sign-ups.")
    else:
        print(f"The advice settled after {settled_at:,} new sign-ups in this replay.")
    print(f"At the last check, {checks[-1][1]} of the 100 recommendations changed.")


if __name__ == "__main__":
    main()
