"""Replay NASA software proposals and check when their estimates settle."""

from random import Random
from statistics import median, quantiles

from demo_marketing_01_remember import read_moot
from demo_marketing_02_guess import nearest_examples
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


TARGETS = EFFORT, BUGS
PANEL_SIZE = 10
INITIAL_HISTORY = 23
CHECK_EVERY = 5
TOLERANCE = 0.10
STABLE_CHECKS = 3


def estimate(proposal, history):
    size, complexity = proposal[SIZE], proposal["cplx"]
    if size is None or size <= 0 or not complexity:
        return None

    peers = [row for row in history if row["cplx"] == complexity]
    estimates = []
    for target in TARGETS:
        closest = nearest_examples(proposal, peers, (SIZE,), target)[:5]
        if len(closest) < 3:
            return None
        estimates.append(median(row[target] for row in closest))
    return tuple(estimates)


def benchmarks(history):
    limits = []
    for target in TARGETS:
        rates = [row[target] / row[SIZE] for row in history if row[target] is not None]
        _, middle, upper = quantiles(rates, method="inclusive")
        limits.append((middle, upper))
    return limits


def advice(proposal, estimates, limits):
    if estimates is None:
        return "Question — need scope, complexity or more comparable results"
    rates = [value / proposal[SIZE] for value in estimates]
    if any(rate > upper for rate, (_, upper) in zip(rates, limits)):
        return "Reject — at least one estimate per 1,000 lines exceeds the historical upper quartile"
    if all(rate <= middle for rate, (middle, _) in zip(rates, limits)):
        return "Approve — both estimates per 1,000 lines are at or below the historical medians"
    return "Question — at least one estimate per 1,000 lines exceeds the historical median"


def steady(previous, current):
    return previous is not None and current is not None and all(
        abs(new - old) <= TOLERANCE * abs(old)
        for old, new in zip(previous, current)
    )


def main():
    projects = list(read_moot(DATA))
    Random(42).shuffle(projects)
    panel = projects[:PANEL_SIZE]
    past = projects[PANEL_SIZE:PANEL_SIZE + INITIAL_HISTORY]
    arrivals = projects[PANEL_SIZE + INITIAL_HISTORY:]
    history = []

    def remember(row):
        if row[SIZE] is not None and row[SIZE] > 0:
            history.append(row)

    def panel_estimates():
        return [estimate(row, history) for _, row in panel]

    for _, row in projects:
        row["cplx"] = (row["cplx"] or "").strip()
    for _, row in past:
        remember(row)

    print("Which proposals should Morgan approve, question or reject?")
    print(f"This shuffled replay starts with {len(history)} past projects. Each proposal")
    print("uses its recorded code size and complexity as planning inputs. Its actual results become")
    print("available to later proposals after the decision is printed.")
    print("Estimates use the median of up to five projects closest in code size")
    print("at the same complexity, with at least three results per estimate.")
    print("The review cutoffs use past staff-months and defects per 1,000 lines.")
    print("They are working rules for review since no budget or defect limits were supplied.\n")

    previous = panel_estimates()
    checks = []
    for arrival, (record, proposal) in enumerate(arrivals, 1):
        estimates = estimate(proposal, history)
        decision = advice(proposal, estimates, benchmarks(history))
        numbers = (f" | about {estimates[0]:,.1f} staff-months and {estimates[1]:,.0f} defects"
                   if estimates is not None else "")
        print(f"  Proposal {arrival:>2} (CSV record {record:>2}) | {decision}{numbers}")
        remember(proposal)

        if arrival % CHECK_EVERY == 0 or arrival == len(arrivals):
            current = panel_estimates()
            count = sum(steady(old, new) for old, new in zip(previous, current))
            checks.append((len(history), count))
            previous = current

    print("\nHow many past projects are enough for the estimates to settle?")
    print(f"We recheck the same {PANEL_SIZE} proposals every {CHECK_EVERY} arrivals.")
    print(f"At least {PANEL_SIZE - 1} must have both estimates move by at most "
          f"{TOLERANCE:.0%} at each of {STABLE_CHECKS} consecutive checks.")
    print("These proposals stay out of the history. Missing estimates do not count as steady.")
    streak = 0
    settled_at = None
    for seen, count in checks:
        print(f"  {seen:>2} past projects | {count:>2} of {PANEL_SIZE} proposals within tolerance")
        streak = streak + 1 if count >= PANEL_SIZE - 1 else 0
        if streak == STABLE_CHECKS:
            settled_at = seen
        elif streak == 0:
            settled_at = None

    if settled_at is None:
        print(f"The estimates had yet to settle after {len(history)} past projects. "
              "This replay did not establish how many are enough.")
    else:
        print(f"The estimates met the stability rule at {settled_at} past projects "
              f"and stayed within it through {len(history)}.")


if __name__ == "__main__":
    main()
