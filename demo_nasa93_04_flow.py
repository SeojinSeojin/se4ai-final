"""Replay NASA software proposals and check when planning estimates settle."""

from random import Random
from statistics import median

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot

OUTCOMES = (EFFORT, DEFECTS)
NEIGHBORS = 10
PANEL_SIZE = 10
BATCH_SIZE = 5
STABLE_CHECKS = 3
TOLERANCE = 0.10
REJECT_RATIO = 1.25


def planning_model(history):
    closest = find_neighbors(history, (SIZE,), neighbors=NEIGHBORS)

    def estimate(proposal):
        matches = closest(proposal)
        return tuple(median(row[key] for row in matches) for key in OUTCOMES)

    benchmarks = tuple(median(row[key] / row[SIZE] for row in history) for key in OUTCOMES)
    return estimate, benchmarks


def advise(proposal, estimate, benchmarks):
    if proposal.get(SIZE, 0) <= 0:
        return "Question. Ask for the estimated code size."
    estimates = estimate(proposal)
    limits = [rate * proposal[SIZE] for rate in benchmarks]
    if any(value > REJECT_RATIO * limit for value, limit in zip(estimates, limits)):
        decision = "Reject"
    elif all(value <= limit for value, limit in zip(estimates, limits)):
        decision = "Approve"
    else:
        decision = "Question"
    effort, defects = estimates
    effort_limit, defect_limit = limits
    return (f"{decision}. Estimated {effort:,.0f} staff-months and {defects:,.0f} defects "
            f"(historical benchmarks for this size: {effort_limit:,.0f} and {defect_limit:,.0f}).")


def main():
    projects = list(load_moot(DATA))
    Random(42).shuffle(projects)
    usable = [(record, row) for record, row in projects
              if row.get(SIZE, 0) > 0 and all(key in row for key in OUTCOMES)]
    if len(usable) < PANEL_SIZE + NEIGHBORS + BATCH_SIZE:
        print("Too few completed projects to replay decisions and check estimate stability.")
        return
    panel = usable[:PANEL_SIZE]
    seed = usable[PANEL_SIZE:PANEL_SIZE + NEIGHBORS]
    reserved = {record for record, _ in panel + seed}
    stream = [(record, row) for record, row in projects if record not in reserved]
    history = [row for _, row in seed]

    print("Should I approve each new software proposal?")
    print("This replay treats the recorded code size as the proposed size and uses a fixed")
    print("shuffled order. Each decision uses only previously completed projects.")
    print("Estimates are medians from the 10 projects closest in size. The screening")
    print("benchmarks are historical median rates per 1,000 lines, scaled to each proposal.")
    print("Approve if both estimates meet their benchmarks. Reject if either is more than")
    print("25% above its benchmark. Question the proposals in between.")
    estimate, benchmarks = planning_model(history)
    previous = [estimate(row) for _, row in panel]
    streak = 0
    settled_at = None

    print()
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream[start:start + BATCH_SIZE]
        for record, row in batch:
            print(f"Proposal {record} — {advise(row, estimate, benchmarks)}")

        # Outcomes are available only once the proposals in this batch have been scored.
        completed = [row for _, row in batch
                     if row.get(SIZE, 0) > 0 and all(key in row for key in OUTCOMES)]
        history.extend(completed)
        estimate, benchmarks = planning_model(history)
        current = [estimate(row) for _, row in panel]
        changed = sum(
            any(abs(new - old) > TOLERANCE * abs(old) for old, new in zip(before, after))
            for before, after in zip(previous, current)
        )
        previous = current
        if changed:
            streak = 0
            settled_at = None
        elif len(completed) == BATCH_SIZE:
            streak += 1
            if streak == STABLE_CHECKS:
                settled_at = len(history)

    print("\nHow many completed projects does it take for the estimates to settle?")
    print("We re-estimate the same 10 proposals kept out of training after each batch.")
    print("To count as settled, neither estimate for any of the 10 can move by more")
    print("than 10% from one check to the next for three full batches, or at any later check.")
    if settled_at is None:
        print(f"Estimates did not settle by this rule within {len(history)} completed projects.")
    else:
        print(f"Estimates settled after {settled_at} completed projects in this replay.")
    print(f"At the last check, {changed} of the 10 proposals moved by more than 10%.")


if __name__ == "__main__":
    main()
