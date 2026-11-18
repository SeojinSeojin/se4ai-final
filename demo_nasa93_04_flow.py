"""Review a proposal immediately or replay proposal arrivals with NASA93."""

from argparse import ArgumentParser
from heapq import nsmallest
from math import isfinite, log
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers


SEED_SIZE = 20
PANEL_SIZE = 10
BATCH_SIZE = 5
TOLERANCE = 0.10
STEADY_CHECKS = 3
REJECT_OVER = 1.25


def estimates(size, history):
    size = log(size)
    peers = nsmallest(10, history, key=lambda row: abs(log(row[SIZE]) - size))
    return tuple(median(row[field] for row in peers) for field in (EFFORT, DEFECTS))


def review(size, caps, history):
    if size is None or size <= 0 or len(history) < 10:
        return "Question | need a positive size estimate and ten completed projects"
    effort, defects = estimates(size, history)
    pressure = max(effort / caps[0], defects / caps[1])
    decision = "Approve" if pressure <= 1 else "Question" if pressure <= REJECT_OVER else "Reject"
    return f"{decision:8} | estimated {effort:,.1f} staff-months and {defects:,.0f} defects"


def complete(row):
    return (row[SIZE] is not None and row[SIZE] > 0
            and all(row[field] is not None for field in (EFFORT, DEFECTS)))


def replay(projects, caps):
    Random(42).shuffle(projects)
    eligible = [entry for entry in projects if complete(entry[1])]
    panel = eligible[:PANEL_SIZE]
    seed = eligible[PANEL_SIZE:PANEL_SIZE + SEED_SIZE]
    reserved = {line for line, _ in panel + seed}
    arrivals = [(line, row) for line, row in projects if line not in reserved]
    history = [row for _, row in seed]

    print("1. What should I do when a proposal arrives?")
    print(f"Simulated arrivals in shuffled order, starting with {len(history)} completed projects.")
    print("Recorded code size stands in for proposed size. Each decision comes before")
    print("that project's actual staff-months and defects are added to the history.")
    print(f"Illustrative limits are {caps[0]:g} staff-months and {caps[1]:g} defects.")
    print("Approve if both estimates fit, question if either exceeds its limit by up to")
    print("25% and neither exceeds it by more, and reject if either is over by more than 25%.")

    def forecasts():
        return [value for _, row in panel for value in estimates(row[SIZE], history)]

    previous = forecasts()
    checkpoints = []
    for seen, (line, row) in enumerate(arrivals, start=1):
        print(f"  CSV line {line:2} | {review(row[SIZE], caps, history)}")
        if complete(row):
            history.append(row)
        if seen % BATCH_SIZE == 0 or seen == len(arrivals):
            current = forecasts()
            change = max(abs(after - before) / max(abs(before), 1)
                         for before, after in zip(previous, current))
            checkpoints.append((seen, len(history), change))
            previous = current

    print("\n2. How many completed projects are enough for steady estimates?")
    print(f"Every {BATCH_SIZE} arrivals, compare both estimates for the same {len(panel)}")
    print(f"held-out sizes. Call them steady after {STEADY_CHECKS} full checks in a row")
    print(f"with every estimate changing by at most {TOLERANCE:.0%}. For estimates below")
    print("one, use one as the comparison base. A later change above the limit resets the count.")
    streak = 0
    steady_at = None
    for seen, count, change in checkpoints:
        print(f"  {count:2} completed projects | largest estimate change {change:6.1%}")
        if change > TOLERANCE:
            streak = 0
            steady_at = None
        elif seen % BATCH_SIZE == 0:
            streak += 1
            if streak == STEADY_CHECKS:
                steady_at = count
    if steady_at is None:
        print(f"Estimates did not meet the stability rule through the end of the replay "
              f"with {len(history)} completed projects.")
    else:
        print(f"Estimates met the stability rule at {steady_at} completed projects "
              f"and stayed within it through {len(history)}.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="proposed size in thousands of lines of code")
    parser.add_argument("--effort-cap", type=float, help="staff-month limit for the proposal")
    parser.add_argument("--defect-cap", type=float, help="defect limit for the proposal")
    args = parser.parse_args()
    projects = read_customers(DATA)
    if all(value is None for value in (args.kloc, args.effort_cap, args.defect_cap)):
        replay(projects, (500, 5000))
        return
    values = (args.kloc, args.effort_cap, args.defect_cap)
    if any(value is None or not isfinite(value) or value <= 0 for value in values):
        parser.error("provide positive finite values for --kloc, --effort-cap and --defect-cap")
    print(review(args.kloc, (args.effort_cap, args.defect_cap),
                 [row for _, row in projects if complete(row)]))


if __name__ == "__main__":
    main()
