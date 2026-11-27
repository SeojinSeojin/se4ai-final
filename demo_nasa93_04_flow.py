"""Replay proposal reviews and check when staffing and defect estimates settle."""

from random import Random
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers


TARGETS = (EFFORT, DEFECTS)
PANEL_SIZE = 10
STARTING_HISTORY = 20
BATCH_SIZE = 10
TOLERANCE = 0.05
STABLE_CHECKS = 3


def estimates(history, proposals):
    return zip(*(
        [median(peer[target] for peer in peers) if peers and proposal[SIZE] else None
         for proposal, peers in zip(
             proposals, similar_customers(history, proposals, (SIZE,), target, neighbors=5)
         )]
        for target in TARGETS
    ))


def review_limits(history):
    limits = []
    for target in TARGETS:
        rates = [row[target] / row[SIZE] for row in history if row[target] is not None]
        limits.append(quantiles(rates, method="inclusive")[::2] if len(rates) >= 2 else None)
    return limits


def review(size, estimate, limits):
    if size is None or size <= 0 or None in estimate or None in limits:
        return "Question", "missing size or too little historical evidence"
    rates = [value / size for value in estimate]
    high = [label for label, rate, (_, upper) in zip(("staffing", "bugs"), rates, limits)
            if rate > upper]
    if high:
        return "Reject", "high estimated " + " and ".join(high) + " per thousand lines"
    if all(rate <= lower for rate, (lower, _) in zip(rates, limits)):
        return "Approve", "low estimated staffing and bugs per thousand lines"
    return "Question", "staffing and bugs do not both meet the low-risk cutoffs"


def settled(before, after):
    return all(
        old is not None and new is not None and abs(new - old) <= TOLERANCE * abs(old)
        for old, new in zip(before, after)
    )


def display(value):
    return "unavailable" if value is None else f"{value:,.1f}"


def main():
    records = list(enumerate(load_customers(DATA), 1))
    Random(42).shuffle(records)
    # Give each replayed proposal only the size assumed known at intake.
    panel = [{SIZE: row[SIZE]} for _, row in records[:PANEL_SIZE]]
    stream = records[PANEL_SIZE:]
    history = [row for _, row in stream[:STARTING_HISTORY] if row[SIZE] and row[SIZE] > 0]

    print("1. Which proposals should Morgan approve, question, or reject?")
    print("This replay shuffles NASA records and treats recorded size as the proposed size.")
    print("Estimates use the median of up to five completed projects closest in size,")
    print("using only projects already available at review time.")
    print("The file has no budget or quality limits, so this demo uses historical quartiles.")
    print("Approve when both estimates per thousand lines are at or below the lower quartile.")
    print("Reject when either exceeds the upper quartile. Question the rest or missing evidence.")
    print("After each decision, the replay makes that project's recorded results available.")
    print("Row numbers start at 1 below the CSV header.\n")

    baseline = list(estimates(history, panel))
    checks = []
    steady = 0
    for arrival, (row_number, row) in enumerate(stream[STARTING_HISTORY:], 1):
        size = row[SIZE]
        estimate = next(estimates(history, [{SIZE: size}])) if size and size > 0 else (None, None)
        decision, reason = review(size, estimate, review_limits(history))
        effort, bugs = map(display, estimate)
        print(f"Proposal {arrival:2d} (row {row_number:2d}, {display(size)} thousand lines)  "
              f"{decision:<8}  {effort} staff-months, {bugs} bugs. {reason.capitalize()}.")
        if size and size > 0:
            history.append(row)

        if arrival % BATCH_SIZE == 0 or arrival == len(stream) - STARTING_HISTORY:
            current = list(estimates(history, panel))
            moved = sum(not settled(old, new) for old, new in zip(baseline, current))
            if moved:
                baseline = current
                steady = 0
            else:
                steady += 1
            checks.append((len(history), moved))

    print("\n2. How many past projects are enough for the estimates to settle?")
    print(f"We recheck the same {PANEL_SIZE} proposals, kept out of the history, every "
          f"{BATCH_SIZE} arrivals and at the end.")
    print(f"We require both estimates for every proposal to stay within {TOLERANCE:.0%} "
          f"of the same baseline for {STABLE_CHECKS} checks.")
    print("When any proposal falls outside that range, we start again from the latest estimates.")
    for count, moved in checks:
        print(f"  {count:2d} past projects  |  {moved} of {PANEL_SIZE} proposals outside the range "
              "or missing an estimate")
    if steady >= STABLE_CHECKS:
        confirmed = checks[len(checks) - steady + STABLE_CHECKS - 1][0]
        print(f"Estimates met the rule at {confirmed} past projects and held through the last check.")
    else:
        print(f"Estimates had yet to settle with {len(history)} past projects in this replay.")


if __name__ == "__main__":
    main()
