"""Replay sign-ups and check how much coupon advice changes as records mature."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import CHANNELS, PROFILE, fit, guess


SEED_SIZE = 200
PANEL_SIZE = 50
CHECK_EVERY = 100
MIN_AGREEMENT = 0.95
SEND_THRESHOLD = 0.20
TARGET = "GoodCouponProspect+"


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    customers = list(enumerate(source, start=1))
    Random(42).shuffle(customers)

    profile_at = [names.index(name) for name in PROFILE]
    outcome_at = [names.index(name) for name in
                  ("RESPONSE+", "CUSTOMER_DAYS+", *CHANNELS.values())]

    def outcomes(row):
        return [row[i] for i in outcome_at]

    panel = [row for _, row in customers[:PANEL_SIZE]]
    seed = [row for _, row in customers[PANEL_SIZE:PANEL_SIZE + SEED_SIZE]]
    stream = customers[PANEL_SIZE + SEED_SIZE:]
    complete = [values for values in map(outcomes, seed) if "?" not in values]
    usual_days = median(days for _, days, *_ in complete)
    usual_purchases = median(sum(counts) for _, _, *counts in complete)

    def profile(row):
        return [row[i] for i in profile_at]

    def record(row):
        values = outcomes(row)
        if "?" in values:
            return profile(row) + ["?"]
        response, days, *counts = values
        qualified = response == 1 and days >= usual_days and sum(counts) >= usual_purchases
        return profile(row) + [int(qualified)]

    header = [*PROFILE, TARGET]
    table = fit(header, [record(row) for row in seed], PROFILE, (TARGET,))

    def advice(row):
        rate = guess(table, profile(row), table.y[0])
        # ezr's running mean can drift slightly at the cutoff.
        return rate is not None and round(rate, 10) >= SEND_THRESHOLD, rate

    def panel_advice():
        return tuple(advice(row)[0] for row in panel)

    print("Should I send this new customer a discount coupon?")
    print(f"Send when at least {SEND_THRESHOLD:.0%} of up to 25 similar customers with known outcomes")
    print(f"responded to the last campaign, made at least {usual_purchases:g} purchases")
    print(f"across store, web and catalog, and had been customers for at least {usual_days:g} days.")
    print("The purchase and tenure thresholds are the medians in the starting records.")
    print("Tenure stands in for staying. Past response does not measure extra sales from a coupon.")
    print(f"This replay uses {SEED_SIZE} past customers to start and shuffles the other records")
    print("to simulate arrivals. Each decision uses only age, income, and children and teens")
    print("at home. Each customer's later results enter the replay after their decision.")

    checks = [(0, panel_advice())]
    sent = 0
    for seen, (number, row) in enumerate(stream, start=1):
        send, rate = advice(row)
        sent += send
        percent = "no known outcomes" if rate is None else f"{rate:.0%} qualified"
        decision = "Send coupon" if send else "Skip coupon"
        print(f"Sign-up {seen:,} (data row {number:,}) — {decision} ({percent})")
        ezr.addRow(table, record(row))
        if seen % CHECK_EVERY == 0 or seen == len(stream):
            checks.append((seen, panel_advice()))

    print(f"\nSend {sent:,} coupons across {len(stream):,} replayed sign-ups.")
    print("\nWhen does the coupon advice settle down?")
    print(f"Every {CHECK_EVERY} sign-ups and at the end, check the same {PANEL_SIZE} profiles kept out of training.")
    print(f"Call the advice steady when at least {MIN_AGREEMENT:.0%} of those decisions match at every")
    print("later check, with at least three later checks to confirm.")
    for index, (seen, baseline) in enumerate(checks[:-3]):
        agreement = min(
            sum(before == after for before, after in zip(baseline, later)) / len(panel)
            for _, later in checks[index + 1:]
        )
        if agreement >= MIN_AGREEMENT:
            print(f"After {seen:,} new sign-ups, at least {agreement:.0%} of decisions matched "
                  f"at every later check through sign-up {len(stream):,}.")
            break
    else:
        print(f"No checkpoint met that rule across the {len(stream):,} replayed sign-ups.")
    print("This measures consistency in the replay. Keep checking as actual results come in.")


if __name__ == "__main__":
    main()
