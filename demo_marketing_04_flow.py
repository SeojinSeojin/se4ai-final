"""Replay coupon decisions using only information available at sign-up."""

from pathlib import Path
from random import Random

import ezr


HISTORY_SIZE = 400
PANEL_SIZE = 200
CHECK_EVERY = 50
QUIET_CHECKS = 3
PRIOR_SIZE = 20
SIGNUPS_PER_COUPON = 5

PURCHASE_GOALS = {
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
}
RELATIONSHIP_GOALS = {"CUSTOMER_DAYS+", "COMPLAIN-"}


def profile(row, positions):
    """Assign a cohort using fields that can be collected at sign-up."""
    age, income, kids, teens = (
        row[positions[name]] for name in ("AGE", "INCOME", "KIDHOME", "TEENHOME")
    )
    age_band = "?" if age == "?" else age // 20
    income_band = "?" if income == "?" else income // 25000
    children = "?" if "?" in (kids, teens) else kids + teens > 0
    return age_band, income_band, children


def outcome(row, goal_groups):
    """Score observed outcomes against frozen historical column summaries."""
    values = []
    for columns in goal_groups:
        scores = []
        for col in columns:
            value = row[col.at]
            if value == "?":
                continue
            # Preserve the actual 0/1 campaign response. Scale other goals.
            score = value if col.txt == "RESPONSE+" else ezr.norm(col, value)
            scores.append(score if col.goal else 1 - score)
        values.append(sum(scores) / len(scores) if scores else "?")
    return values


def learn(cohorts, key, values):
    stats = cohorts.setdefault(key, [ezr.Num() for _ in values])
    for col, value in zip(stats, values):
        ezr.add(col, value)


def eligible(cohorts, key, baseline):
    stats = cohorts.get(key)
    if stats is None:
        return False
    lifts = [
        col.n * (col.mu - overall.mu) / (col.n + PRIOR_SIZE)
        for col, overall in zip(stats, baseline)
    ]
    response, shopping, relationship = lifts
    return response > 0 and 2 * response + shopping + relationship > 0


def main():
    source = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    rows = ezr.csv(str(source))
    names = next(rows)
    positions = {name: index for index, name in enumerate(names)}
    customers = list(enumerate(rows, start=1))
    Random(42).shuffle(customers)
    history = customers[:HISTORY_SIZE]
    panel = customers[HISTORY_SIZE:HISTORY_SIZE + PANEL_SIZE]
    stream = customers[HISTORY_SIZE + PANEL_SIZE:]

    reference = ezr.Tbl([names] + [row for _, row in history])
    goal_groups = [
        [col for col in reference.y if col.txt == "RESPONSE+"],
        [col for col in reference.y if col.txt in PURCHASE_GOALS],
        [col for col in reference.y if col.txt in RELATIONSHIP_GOALS],
    ]
    baseline = [ezr.Num() for _ in goal_groups]
    cohorts = {}
    for _, row in history:
        values = outcome(row, goal_groups)
        for col, value in zip(baseline, values):
            ezr.add(col, value)
        learn(cohorts, profile(row, positions), values)

    panel_profiles = [profile(row, positions) for _, row in panel]
    previous = [eligible(cohorts, key, baseline) for key in panel_profiles]
    sent = quiet = 0
    last_change = 0
    confirmed_at = None

    print("Coupon advice for Sam")
    print(f"This replay starts with {HISTORY_SIZE} historical customers and uses a")
    print("shuffled sign-up order because the file has no sign-up timestamps.")
    print("Advice uses age, income and children at home. It favors groups with")
    print("above-average campaign response and weighs shopping, tenure and complaints.")
    print("Tenure is a proxy for staying. Past responses describe who responded")
    print("historically. Measuring extra sales from coupons requires a comparison group.")
    print(f"Assumed budget: at most one coupon for every {SIGNUPS_PER_COUPON} sign-ups.")
    print("For this replay, recorded outcomes become available after each decision.")

    for seen, (customer, row) in enumerate(stream, start=1):
        key = profile(row, positions)
        if not eligible(cohorts, key, baseline):
            advice = "Skip coupon (group has not cleared the score threshold)"
        elif sent >= seen // SIGNUPS_PER_COUPON:
            advice = "Skip coupon (budget limit reached)"
        else:
            advice = "Send coupon"
            sent += 1
        print(f"Sign-up {seen:4d} (data row {customer:4d})  {advice}")

        learn(cohorts, key, outcome(row, goal_groups))
        if seen % CHECK_EVERY == 0 or seen == len(stream):
            current = [eligible(cohorts, key, baseline) for key in panel_profiles]
            changes = sum(before != after for before, after in zip(previous, current))
            if changes:
                quiet = 0
                last_change = seen
                confirmed_at = None
            elif seen % CHECK_EVERY == 0:
                quiet += 1
                if quiet == QUIET_CHECKS:
                    confirmed_at = seen
            previous = current

    print(f"\nRecommended {sent} coupons across {len(stream)} new sign-ups.")
    print(f"Every {CHECK_EVERY} sign-ups, we compare coupon eligibility for the same")
    print(f"{PANEL_SIZE} held-out customers, before applying the budget limit.")
    if confirmed_at is None:
        print(f"Advice had yet to settle after {len(stream)} sign-ups.")
        print(f"We require {QUIET_CHECKS} consecutive checks with zero changes.")
    else:
        print(f"Advice met the stability rule after {confirmed_at} new sign-ups.")
        print(f"The last change was detected at the {last_change}-sign-up check."
              if last_change else "The panel advice held steady from the start.")
        print(f"That means {QUIET_CHECKS} consecutive checks with zero changes,")
        print("and the panel advice still matched at the end of the replay.")


if __name__ == "__main__":
    main()
