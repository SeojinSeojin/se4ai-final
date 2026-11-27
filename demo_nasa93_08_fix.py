"""Find small, historically grounded changes for NASA software planning."""

from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_02_guess import COMPLEXITY, PEER_COUNT, PLANNED_KLOC
from demo_nasa93_03_certify import per_kloc
from demo_nasa93_04_flow import estimates
from demo_nasa93_05_blame import DRIVERS, RATINGS
from demo_nasa93_07_choose import rating

RANK = {value: index for index, value in enumerate(RATINGS)}
FIXED = ("cplx", "rely")
LINES_PER_STEP = 100


def budget_fix(rows):
    print("1. Smallest scope cut that brings the proposal within budget")
    rates = [rate for row in rows if rating(row, "cplx") == COMPLEXITY
             and (rate := per_kloc(row, EFFORT)) is not None]
    if not rates:
        print("There are no comparable effort records for setting a cap.")
        return

    cap = PLANNED_KLOC * median(rates)
    planned = PLANNED_KLOC * 1000

    def forecast(lines):
        results, counts = estimates({SIZE: lines / 1000, "cplx": COMPLEXITY}, rows)
        return results[0] if counts[0] == PEER_COUNT else None

    baseline = forecast(planned)
    print(f"Assume {planned:,} lines of code and {RATINGS[COMPLEXITY]} complexity.")
    print(f"Use a fixed planning cap of {cap:,.1f} staff-months. Multiply the original")
    print("scope by the median effort per line for projects of the same complexity.")
    if baseline is None:
        print("Too few comparable projects have known effort.")
    elif baseline <= cap:
        print(f"The current estimate is {baseline:,.1f} staff-months. Keep the current scope.")
    else:
        print(f"The current estimate is {baseline:,.1f} staff-months using the "
              f"{PEER_COUNT} closest projects by size.")
        print(f"Keep complexity fixed and test scope cuts in {LINES_PER_STEP}-line steps.")
        for lines in range(planned - LINES_PER_STEP, 0, -LINES_PER_STEP):
            effort = forecast(lines)
            if effort is not None and effort <= cap:
                print(f"Defer about {planned - lines:,} lines, leaving {lines:,}. "
                      f"Estimated effort drops to {effort:,.1f} staff-months.")
                return
        print("None of the scope cuts tested meets the cap with enough comparable projects.")


def quality_fix(records):
    print("\n2. Smallest profile change toward the lowest-bug projects")
    cases = [(line, row, rate) for line, row in records
             if (rate := per_kloc(row, DEFECTS)) is not None]
    if len(cases) < 2:
        print("Too few projects have both code size and bug counts.")
        return
    low, _, high = quantiles([rate for _, _, rate in cases], method="inclusive")
    matches = []
    for source, current, before in cases:
        if before < high:
            continue
        for target, peer, after in cases:
            if (after > low or after >= before or not 0.5 <= peer[SIZE] / current[SIZE] <= 2
                    or any(rating(current, key) != rating(peer, key) for key in FIXED)):
                continue
            changes = [(key, rating(current, key), rating(peer, key)) for key in DRIVERS
                       if rating(current, key) != rating(peer, key)]
            if not changes or any(a not in RANK or b not in RANK for _, a, b in changes):
                continue
            steps = sum(abs(RANK[a] - RANK[b]) for _, a, b in changes)
            matches.append((len(changes), steps, abs(peer[SIZE] - current[SIZE]),
                            source, target, before, after, changes))

    print("With no team profile supplied, use an example from the highest-bug quarter.")
    print("Compare with the lowest-bug quarter at the same complexity and required")
    print("reliability, allowing up to a factor of two in code size.")
    print("Use the number of changed ratings as a proxy for cost, breaking ties by")
    print("total rating steps and then closeness in size. The archive has no change prices.")
    if not matches:
        print("No comparable pair shows a change between the two groups.")
        return

    count, _, _, source, target, before, after, changes = min(matches)
    print(f"The closest profile change takes {count} adjustments. The projects on CSV")
    print(f"lines {source} and {target} recorded {before:.1f} and {after:.1f} bugs per 1,000 lines.")
    for key, old, new in changes:
        print(f"  {DRIVERS[key]} from {RATINGS[old]} to {RATINGS[new]}.")
    print("The two projects show what the better-performing profile looked like.")
    print("The bug rates are historical observations and the effect of the changes is unknown.")


def main():
    records = list(customers(DATA))
    budget_fix([row for _, row in records])
    quality_fix(records)


if __name__ == "__main__":
    main()
