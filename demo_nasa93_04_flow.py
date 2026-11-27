"""Replay proposal decisions and track when effort and defect estimates settle."""

from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_02_guess import estimate


OUTCOMES = (EFFORT, DEFECTS)
STARTING_PROJECTS = 15
CHECK_EVERY = 5
HOLDOUT_SIZE = 9


def forecasts(history, size):
    return tuple(estimate(history, size, outcome) for outcome in OUTCOMES)


def review(history, size, rates):
    if size is None:
        return "Question — provide a software size estimate."
    samples = forecasts(history, size)
    if any(len(values) < 5 for values in samples):
        return "Question — fewer than five comparable records for an estimate."
    effort, defects = map(median, samples)
    sizes = [row[SIZE] for row in history if row[SIZE] is not None]
    if not min(sizes) <= size <= max(sizes):
        decision = "Question — size is outside the range of past projects"
    else:
        over = sum(value > size * rate for value, rate in zip((effort, defects), rates))
        decision = (
            "Approve — both estimates are within planning limits",
            "Question — one estimate exceeds its planning limit",
            "Reject — both estimates exceed planning limits",
        )[over]
    return f"{decision}. Estimate {effort:,.1f} staff-months and {defects:,.1f} defects."


def main():
    records = list(load_customers(DATA))
    Random(93).shuffle(records)
    holdout = [(line, row[SIZE]) for line, row in records if row[SIZE] is not None][:HOLDOUT_SIZE]
    if len(holdout) < HOLDOUT_SIZE or len(records) <= HOLDOUT_SIZE + STARTING_PROJECTS:
        print("Question all proposals for now. Too few records to replay decisions or check stability.")
        return
    held_out = {line for line, _ in holdout}
    arrivals = [(line, row) for line, row in records if line not in held_out]
    history = [row for _, row in arrivals[:STARTING_PROJECTS]]
    proposals = arrivals[STARTING_PROJECTS:]
    benchmark = [
        [row[outcome] / row[SIZE] for row in history if row[SIZE] and row[outcome] is not None]
        for outcome in OUTCOMES
    ]
    if not all(benchmark):
        print("Question all proposals for now. Starting records cannot establish both planning limits.")
        print("More recorded outcomes are needed to check when estimates settle.")
        return
    rates = tuple(map(median, benchmark))

    print("Which proposals should Morgan approve, question, or reject?")
    print("This replay shuffles historical projects. Each proposal supplies its software size.")
    print("Its actual effort and defects enter the history after the decision,")
    print("assuming those outcomes are available before the next proposal arrives.")
    print("Estimates use the median of the five closest projects by software size on a log scale.")
    print(f"For this demo, the median rates from the first {len(history)} projects")
    print("set fixed planning limits of")
    print(f"{rates[0]:.2f} staff-months and {rates[1]:.2f} defects per 1,000 lines.")

    snapshots = []

    def checkpoint():
        estimates = []
        for _, size in holdout:
            samples = forecasts(history, size)
            if any(len(values) < 5 for values in samples):
                return
            estimates.extend(map(median, samples))
        snapshots.append((len(history), tuple(estimates)))

    checkpoint()
    for index, (line, row) in enumerate(proposals, start=1):
        size = row[SIZE]
        scope = "size missing" if size is None else f"{size:,.1f} thousand lines"
        print(f"Proposal {index} (CSV line {line}, {scope}) — {review(history, size, rates)}")
        history.append(row)
        if index % CHECK_EVERY == 0 or index == len(proposals):
            checkpoint()

    print("\nHow much history did it take for estimates to settle?")
    print(f"We kept {len(holdout)} project sizes out of the history and re-estimated their")
    print(f"effort and defects every {CHECK_EVERY} arrivals, at the start, and at the end.")
    print("We call the estimates settled when all values match exactly at three")
    print("or more consecutive checks through the final check.")
    streak = 0
    if snapshots:
        final = snapshots[-1][1]
        for count, estimates in reversed(snapshots):
            if estimates != final:
                break
            settled_at = count
            streak += 1
    if streak >= 3:
        print(f"Estimates stopped changing at {settled_at} past projects on these checks.")
        print(f"They matched through {len(history)} past projects across {streak} checks.")
    else:
        print(f"After {len(history)} past projects, estimates have yet to settle by this rule.")
        if streak == 1 and len(snapshots) > 1:
            print("At least one estimate changed between the last two checks.")
        else:
            print(f"The final estimates matched at {streak} consecutive checks.")


if __name__ == "__main__":
    main()
