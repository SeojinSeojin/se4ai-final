"""Replay NASA93 proposals and measure how estimates change with experience."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_nasa93_02_guess import closest_customers


TARGETS = ("Effort-", "Defects-")
INITIAL_HISTORY = 30
PROBE_COUNT = 10
REJECT_MARGIN = 1.25
STABLE_MARGIN = 0.10
STABLE_ADDITIONS = 5


def estimate(names, history, proposal, inputs):
    available = {name for name, i in inputs.items() if proposal[i] != "?"}
    if not available:
        return None
    _, targets, neighbors = closest_customers(names, history, proposal, available, TARGETS)
    return tuple(median(row[i] for row in neighbors) for i in targets)


def advice(estimates, size, rates):
    if estimates is None or size == "?" or size <= 0:
        return "Question", "more planning information needed"
    comparisons = [(value, rate * size) for value, rate in zip(estimates, rates)]
    if any(value > REJECT_MARGIN * limit for value, limit in comparisons):
        return "Reject", "at least one estimate exceeds its benchmark by over 25%"
    if any(value > limit for value, limit in comparisons):
        return "Question", "at least one estimate exceeds its benchmark"
    return "Approve", "both estimates meet their benchmarks"


def within_margin(current, baseline):
    return all(
        abs(new - old) <= STABLE_MARGIN * max(abs(old), 1)
        for estimates, reference in zip(current, baseline)
        for new, old in zip(estimates, reference)
    )


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    names = source.names
    size_col = names.index("Kloc+")
    id_col = names.index("idX")
    targets = [names.index(name) for name in TARGETS]
    inputs = {col.txt: col.at for col in source.x}
    inputs["Kloc+"] = size_col
    input_cols = set(inputs.values())

    def proposal(row):
        return [value if i in input_cols else "?" for i, value in enumerate(row)]

    def completed(row):
        return all(row[i] != "?" for i in targets)

    records = source.rows[:]
    Random(42).shuffle(records)
    probes = [proposal(row) for row in records[:PROBE_COUNT]]
    probes = [row for row in probes if any(row[i] != "?" for i in input_cols)]
    pool = records[PROBE_COUNT:]
    eligible = [i for i, row in enumerate(pool) if completed(row)]
    if len(eligible) < INITIAL_HISTORY:
        print("Too few completed projects with recorded effort and defects to start.")
        return
    start = eligible[INITIAL_HISTORY - 1] + 1
    history = [pool[i] for i in eligible[:INITIAL_HISTORY]]
    seed = [row for row in history if row[size_col] != "?" and row[size_col] > 0]
    if not seed:
        print("The starting projects have no positive code sizes for setting benchmarks.")
        return
    rates = tuple(median(row[i] / row[size_col] for row in seed) for i in targets)

    def probe_estimates():
        return [estimate(names, history, row, inputs) for row in probes]

    baseline = probe_estimates()
    baseline_at = len(history)

    print("Should I approve, question, or reject each proposal?")
    print(f"This shuffled replay starts with {len(history)} completed NASA93 projects.")
    print("Recorded code size stands in for planned size. Each estimate is the median")
    print("from up to 30 similar completed projects, using size and planning ratings.")
    print("For this demo, the starting projects set these benchmarks per 1,000 lines:")
    print(f"  {rates[0]:.2f} staff-months and {rates[1]:.2f} defects.")
    print("Approve if both estimates meet the size-adjusted benchmarks. Reject if either")
    print("is more than 25% over. Question the rest or ask for missing planning details.")
    print()
    for arrival, row in enumerate(pool[start:], start=1):
        estimates = estimate(names, history, proposal(row), inputs)
        action, reason = advice(estimates, row[size_col], rates)
        forecast = (
            f"{estimates[0]:,.1f} staff-months, {estimates[1]:,.0f} defects"
            if estimates is not None else "estimates unavailable"
        )
        print(f"  Arrival {arrival:>2} (project ID {row[id_col]:>2})  "
              f"{action:<8}  {forecast} ({reason})")

        # The proposal's outcomes become available only after giving advice.
        if completed(row):
            history.append(row)
            current = probe_estimates()
            if not within_margin(current, baseline):
                baseline, baseline_at = current, len(history)

    print("\nWhen did the effort and defect estimates settle?")
    if not probes:
        print("No reserved proposals have known planning details for checking stability.")
        return
    print(f"We re-estimated the same {len(probes)} reserved proposals after every completed")
    print("project. They were kept out of the learning history. We count estimates as")
    print("settled after five consecutive additions during which both estimates for")
    print("every reserved proposal stay within 10% of the window's starting estimates")
    print("(with a minimum tolerance of 0.1 staff-month or defect).")
    stable_at = baseline_at + STABLE_ADDITIONS
    if stable_at <= len(history):
        print(f"Estimates settled at {stable_at} completed projects and stayed within")
        print(f"that tolerance through the final check at {len(history)} projects.")
    else:
        print(f"Estimates had yet to settle after {len(history)} completed projects.")
        print(f"The latest run within tolerance lasted {len(history) - baseline_at} "
              "consecutive additions.")


if __name__ == "__main__":
    main()
