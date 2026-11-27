"""Replay NASA software proposals and check when their estimates settle."""

from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_02_guess import PEER_COUNT, nearest
from demo_nasa93_03_certify import per_kloc

TARGETS = (EFFORT, DEFECTS)
SEED_COUNT, PANEL_COUNT = 25, 8
CHECK_EVERY, STABLE_CHECKS = 5, 3
TOLERANCE, REJECT_MARGIN = 0.05, 0.25


def profile(row):
    return {SIZE: row[SIZE], "cplx": (row["cplx"] or "").strip()}


def estimates(proposal, history):
    size, complexity = proposal[SIZE], proposal["cplx"]
    peers = [
        row for row in history
        if row[SIZE] is not None and row[SIZE] > 0
        and (row["cplx"] or "").strip() == complexity
    ] if size and size > 0 and complexity not in ("", "?") else []
    predictions, counts = [], []
    for target in TARGETS:
        closest = nearest(proposal, peers, (SIZE,), target)[:PEER_COUNT]
        predictions.append(median(row[target] for row in closest) if closest else None)
        counts.append(len(closest))
    return predictions, counts


def advice(proposal, predictions, counts, limits):
    if min(counts) < PEER_COUNT:
        return f"Question (fewer than {PEER_COUNT} comparable projects for at least one estimate)"
    ratios = [value / (proposal[SIZE] * limit) for value, limit in zip(predictions, limits)]
    if max(ratios) > 1 + REJECT_MARGIN:
        return "Reject (projected effort or bugs more than 25% above benchmark)"
    if max(ratios) > 1:
        return "Question (projected effort or bugs above benchmark)"
    return "Approve (both estimates within benchmark)"


def within_tolerance(previous, current):
    return all(
        before is not None and after is not None
        and abs(after - before) <= TOLERANCE * abs(before)
        for before, after in zip(previous, current)
    )


def main():
    records = list(customers(DATA))
    Random(42).shuffle(records)
    panel_end = SEED_COUNT + PANEL_COUNT
    history = [row for _, row in records[:SEED_COUNT]]
    panel = [profile(row) for _, row in records[SEED_COUNT:panel_end]]
    stream = records[panel_end:]
    limits = tuple(
        median(rate for row in history if (rate := per_kloc(row, target)) is not None)
        for target in TARGETS
    )

    def panel_estimates():
        return [value for proposal in panel for value in estimates(proposal, history)[0]]

    print("1. Which proposals should Morgan approve, question, or reject?")
    print(f"This replay shuffles completed projects and starts with {len(history)} past projects.")
    print(f"Each proposal uses planned code size (historical delivered size in this replay) and")
    print(f"complexity. Estimates are medians from up to {PEER_COUNT} closest projects by size")
    print("with the same complexity and a recorded result.")
    print(f"For this demo, multiply the starting medians of {limits[0]:.1f} staff-months and")
    print(f"{limits[1]:.1f} bugs per 1,000 lines by the proposed size to get its benchmarks.")
    print(f"Approve when both estimates meet their benchmarks and each has {PEER_COUNT} peers.")
    print("Reject when either estimate is more than 25% above benchmark with enough peers.")
    print("Question intermediate cases or proposals with too few peers.")
    print()

    anchor = panel_estimates()
    streak, stable_at = 0, None
    for number, (line, row) in enumerate(stream, 1):
        proposal = profile(row)
        predictions, counts = estimates(proposal, history)
        effort, bugs = ("unknown" if value is None else f"{value:,.1f}" for value in predictions)
        decision = advice(proposal, predictions, counts, limits)
        print(f"Proposal {number:2} (CSV line {line:2}) | {decision} | "
              f"{effort} staff-months, {bugs} bugs")

        # Outcomes become available only after the decision in this replay.
        history.append(row)
        full_check = number % CHECK_EVERY == 0
        if full_check or number == len(stream):
            current = panel_estimates()
            if not within_tolerance(anchor, current):
                anchor, streak, stable_at = current, 0, None
            elif full_check:
                streak += 1
                if streak == STABLE_CHECKS:
                    stable_at = len(history)

    print("\n2. How many completed projects did it take for estimates to settle?")
    print(f"We held {len(panel)} proposals out of the estimation history and recalculated both")
    print(f"estimates every {CHECK_EVERY} completed projects and at the end. To settle, all estimates")
    print(f"had to stay within {TOLERANCE:.0%} of the same reference reading for {STABLE_CHECKS}")
    print("full checks in a row and through the final check. Any missing estimate or")
    print("larger movement resets the check and establishes a new reference reading.")
    if stable_at is None:
        print(f"The estimates had yet to settle after {len(history)} completed projects in this replay.")
    else:
        print(f"The estimates met this rule after {stable_at} completed projects in this replay.")
    print("In practice, add a project's results to the history when it finishes.")


if __name__ == "__main__":
    main()
