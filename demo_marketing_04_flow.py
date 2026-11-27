"""Replay sign-ups and check whether coupon decisions settle as evidence grows."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import percentile, read_customers
from demo_marketing_02_guess import PROFILE, predict


TARGETS = ("RESPONSE", "purchases", "CUSTOMER_DAYS")
BATCH = 200
AGREEMENT = 0.95
CHECKS = 3


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    calibration, audit, seed, stream = (
        customers[:100], customers[100:180], customers[180:980], customers[980:]
    )
    training = []

    def learn(rows):
        training.extend(row for row in rows
                        if all(row[name] is not None for name in TARGETS))

    learn(seed)
    purchase_ranks, tenure_ranks = (
        sorted(row[name] for row in training) for name in TARGETS[1:]
    )

    def scores(rows):
        for response, purchases, tenure in predict(training, rows, PROFILE, TARGETS, 25):
            yield mean((response, percentile(purchases, purchase_ranks),
                        percentile(tenure, tenure_ranks)))

    cutoff = sorted(scores(calibration), reverse=True)[len(calibration) // 10 - 1]

    def decisions(rows):
        return [score >= cutoff for score in scores(rows)]

    print("Should I send this new customer a discount coupon?")
    print("This replay uses only details available at sign-up. It looks at 25 similar")
    print("customers and gives equal weight to past campaign response, purchase rank")
    print("and time as a customer. Time on file is a rough stand-in for staying.")
    print("The starting cutoff targets about 1 in 10 sign-ups in a separate sample.")
    print("The share getting coupons can vary. Past records show who might respond.")
    print("A coupon test would measure how many extra purchases the offer produces.")
    print("Record numbers count data rows from 1, excluding the CSV header.\n")

    previous = decisions(audit)
    history = []
    sent = 0
    for start in range(0, len(stream), BATCH):
        batch = stream[start:start + BATCH]
        for row, send in zip(batch, decisions(batch)):
            sent += send
            advice = "SEND coupon" if send else "SKIP coupon"
            print(f"  Sign-up {row['record']:>4} | {advice}")

        # The replay makes this batch's later outcomes available after scoring it.
        learn(batch)
        current = decisions(audit)
        unchanged = sum(before == after for before, after in zip(previous, current))
        history.append((start + len(batch), unchanged / len(audit)))
        previous = current

    print(f"\nRecommended coupons for {sent:,} of {len(stream):,} replayed sign-ups.")
    print("\nWhen does the advice settle?")
    print(f"  After each batch we recheck the same {len(audit)} separate profiles.")
    print(f"  We call it steady after {CHECKS} updates in a row with at least")
    print(f"  {AGREEMENT:.0%} of those decisions unchanged from the previous update.")
    streak = 0
    for seen, agreement in history:
        print(f"  After {seen:>5,} new sign-ups, {agreement:>6.1%} of decisions stayed the same.")
        streak = streak + 1 if agreement >= AGREEMENT else 0
        if streak == CHECKS:
            steady_at = seen
    if streak >= CHECKS:
        print(f"  Advice met the steady rule after {steady_at:,} new sign-ups and")
        print("  continued to meet it through the end of this replay.")
    else:
        print(f"  Advice did not meet the steady rule at the end of {len(stream):,} sign-ups.")
    print("  Updates use later shopping and campaign outcomes once they become available.")


if __name__ == "__main__":
    main()
