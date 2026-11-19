"""Replay sign-ups and measure how often the coupon advice changes."""

from random import Random
from statistics import quantiles

import ezr
from demo_marketing_01_remember import PURCHASE_CHANNELS
from demo_marketing_02_guess import RESPONSE, SIGNUP_FEATURES, fit, guess


TARGETS = (RESPONSE, *PURCHASE_CHANNELS, "CUSTOMER_DAYS+")
PANEL_SIZE = 100
START = 300
STEP = 200
MAX_CHANGES = 5
MIN_CHECKS = 3


def score(model, profile, baseline):
    response, *outcomes = guess(model, profile)
    if response is None or None in outcomes or all(value == "?" for value in profile):
        return None
    purchases = sum(outcomes[:-1])
    tenure = outcomes[-1]
    return (
        0.5 * response
        + 0.25 * ezr.norm(baseline.purchases, purchases)
        + 0.25 * ezr.norm(baseline.tenure, tenure)
    )


def send_coupon(model, profile, baseline, cutoff):
    """Decide from age, income, and counts of children and teens at home."""
    estimate = score(model, profile, baseline)
    return estimate is not None and estimate >= cutoff


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    panel, calibration, history = (
        records[:PANEL_SIZE], records[PANEL_SIZE:2 * PANEL_SIZE], records[2 * PANEL_SIZE:]
    )
    train = [row for _, row in history]
    initial = fit(names, train[:START], SIGNUP_FEATURES, TARGETS)
    _, *channels, tenure = [col.at for col in initial.y]
    purchase_totals = [
        sum(row[i] for i in channels)
        for row in initial.rows if all(row[i] != "?" for i in channels)
    ]
    baseline = ezr.o(
        purchases=ezr.adds(purchase_totals),
        tenure=initial.cols[tenure],
    )
    calibration_profiles = fit(names, (row for _, row in calibration), SIGNUP_FEATURES, ())
    scores = [score(initial, row, baseline) for row in calibration_profiles.rows]
    cutoff = quantiles([value for value in scores if value is not None], n=10)[-1]
    profiles = fit(names, (row for _, row in panel), SIGNUP_FEATURES, ()).rows

    print("When does the coupon advice settle?")
    print("This replay uses historical customers in shuffled order. Each update adds customers "
          "whose shopping, response and tenure are now known.")
    print("At each update we score the same 100 separate sign-ups. Advice counts as steady "
          "when at most 5 decisions differ from the start of a run for at least 3 checks.")

    anchor = None
    checks = 0
    checkpoints = [*range(START, len(train), STEP), len(train)]
    for count in checkpoints:
        model = fit(names, train[:count], SIGNUP_FEATURES, TARGETS)
        decisions = [send_coupon(model, profile, baseline, cutoff) for profile in profiles]
        changes = 0 if anchor is None else sum(a != b for a, b in zip(anchor, decisions))
        if anchor is None or changes > MAX_CHANGES:
            anchor, steady_since, checks = decisions, count, 0
        checks += 1
        print(f"  {count:>5,} customers with outcomes | {sum(decisions):>2} coupons out of 100 "
              f"| {changes:>2} decisions changed against the current benchmark"
              + (" before resetting it" if changes > MAX_CHANGES else ""))

    if checks >= MIN_CHECKS:
        print(f"Advice stayed within 5 changes from {steady_since:,} through {count:,} "
              f"customers with outcomes ({checks} checks).")
    else:
        print("The advice was still changing at the end of the replay. "
              f"Even {count:,} customers with outcomes were too few under this rule.")

    print("\nShould I send this new customer a discount coupon?")
    print("Use age, income and the numbers of children and teens at home. The score gives "
          "response half the weight and splits the rest between purchases and time as a customer.")
    print("The coupon cutoff targets roughly the top 10% in the starting calibration group. "
          "The number sent can vary as new customers arrive.")
    for (record, _), decision in list(zip(panel, decisions))[:10]:
        print(f"  Sign-up from CSV record {record:,} — {'Send a coupon' if decision else 'Skip the coupon'}")
    print("These recommendations use past behavior to prioritize contacts. Measuring extra sales "
          "from the discount would require a comparison group that receives no coupon.")


if __name__ == "__main__":
    main()
