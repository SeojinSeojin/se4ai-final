"""Replay proposal reviews and track how much the estimates move."""

from random import Random

from demo_nasa93_02_guess import BUGS, DATA, EFFORT, SIZE, estimate, read_customers


PANEL_SIZE = 8
START_HISTORY = 25
BATCH = 5
TOLERANCE = 0.05
STABLE_CHECKS = 3
LIMITS_PER_KLOC = (5, 30)


def forecast(history, size):
    proposal = {SIZE: size}
    return tuple(estimate(history, proposal, (SIZE,), target) for target in (EFFORT, BUGS))


def classify(size, estimates):
    over = sum(value > rate * size for value, rate in zip(estimates, LIMITS_PER_KLOC))
    return ("Approve", "Question", "Reject")[over]


def moved(before, after):
    return any(
        abs(new - old) > TOLERANCE * abs(old)
        for old, new in zip(before, after)
    )


def main():
    records = [
        (line, row) for line, row in read_customers(DATA)
        if row[SIZE] is not None and row[SIZE] > 0
        and row[EFFORT] is not None and row[BUGS] is not None
    ]
    if len(records) <= PANEL_SIZE + START_HISTORY:
        print("Too few complete project records to replay reviews and check estimate stability.")
        return

    Random(42).shuffle(records)
    panel = [row[SIZE] for _, row in records[:PANEL_SIZE]]
    split = PANEL_SIZE + START_HISTORY
    history = [row for _, row in records[PANEL_SIZE:split]]
    replay = records[split:]
    previous = [forecast(history, size) for size in panel]
    checkpoints = []
    streak = 0

    print("1. Should I approve, question, or reject each proposal?")
    print("This replay treats historical code size as the proposed size and starts")
    print(f"with {len(history)} completed projects. Each estimate averages up to 25")
    print("completed projects closest in size. After each group is reviewed,")
    print("its recorded effort and defects become available for future estimates.")
    effort_limit, defect_limit = LIMITS_PER_KLOC
    print(f"Example limits per 1,000 lines of code (KLOC) are {effort_limit} staff-months")
    print(f"and {defect_limit} defects. Approve if both estimates meet their limits,")
    print("question if one exceeds its limit, and reject if both exceed their limits.")
    for start in range(0, len(replay), BATCH):
        batch = replay[start:start + BATCH]
        for line, row in batch:
            size = row[SIZE]
            estimates = forecast(history, size)
            effort, defects = estimates
            print(f"  CSV line {line:>2} | {size:>6,.1f} KLOC | {classify(size, estimates):<8}"
                  f" | {effort:>7,.1f} staff-months | {defects:>8,.1f} defects")
        history.extend(row for _, row in batch)
        current = [forecast(history, size) for size in panel]
        changes = sum(moved(old, new) for old, new in zip(previous, current))
        checkpoints.append((len(history), changes))
        streak = 0 if changes else streak + 1
        previous = current

    print("\n2. How much history is enough for the estimates to settle?")
    print(f"We re-estimate the same {len(panel)} held-out project sizes after each group.")
    print(f"Estimates count as settled after {STABLE_CHECKS} consecutive checks where")
    print(f"every effort and defect estimate moves by at most {TOLERANCE:.0%} from the prior check.")
    for count, changes in checkpoints:
        print(f"  {count:>2} completed projects | {changes} of {len(panel)} sizes moved beyond tolerance")
    if streak >= STABLE_CHECKS:
        settled_at = checkpoints[-streak + STABLE_CHECKS - 1][0]
        print(f"Estimates settled at {settled_at} completed projects and held through the final check.")
    else:
        print(f"Estimates had yet to settle after {len(history)} completed projects in this replay.")


if __name__ == "__main__":
    main()
