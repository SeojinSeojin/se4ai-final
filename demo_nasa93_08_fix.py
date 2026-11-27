"""Find the smallest historically supported upgrades for two NASA project examples."""

from collections import defaultdict
from random import Random
from statistics import median, quantiles

from demo_marketing_02_guess import nearest_examples
from demo_nasa93_04_flow import BUGS, DATA, EFFORT, SIZE, benchmarks, read_moot
from demo_nasa93_05_blame import LEVELS, RATINGS


LEVERS = ("pmat", "pcap")
ORDER = {level: rank for rank, level in enumerate(LEVELS)}
PANEL_SIZE = 25


def setup(row):
    return tuple(row[field] for field in LEVERS)


def estimates(row, groups, target):
    for options, history in groups[row["cplx"]].items():
        peers = nearest_examples(row, history, (SIZE,), target)[:5]
        if len(peers) >= 3:
            yield options, (median(peer[target] / peer[SIZE] for peer in peers), len(peers))


def show_fix(panel, groups, target, limit):
    cases = []
    for record, row in panel:
        current = setup(row)
        results = dict(estimates(row, groups, target))
        if current not in results or results[current][0] <= limit:
            continue
        if target == BUGS:
            if row[BUGS] is None or row[BUGS] / row[SIZE] <= limit:
                continue
            priority = row[BUGS] / row[SIZE]
        else:
            priority = (results[current][0] - limit) * row[SIZE]
        cases.append((priority, record, row, results))

    if not cases:
        print("The examples had no qualifying case with enough comparable records.")
        return

    _, record, row, results = max(cases, key=lambda case: (case[0], -case[1]))
    current = setup(row)
    before, before_count = results[current]
    scale = row[SIZE] if target == EFFORT else 1
    unit = "staff-months" if target == EFFORT else "defects per 1,000 lines"
    print(f"Example record {record} covers {row[SIZE]:g} thousand lines at "
          f"{LEVELS[row['cplx']]} complexity.")
    if target == BUGS:
        print(f"It recorded {row[BUGS] / row[SIZE]:,.2f} {unit}.")
    print(f"Current setup estimates {before * scale:,.2f} {unit} from {before_count} "
          f"projects, against a target of {limit * scale:,.2f}.")

    candidates = []
    for options, (after, count) in results.items():
        steps = [ORDER[new] - ORDER[old] for old, new in zip(current, options)]
        if min(steps) >= 0 and after <= limit:
            candidates.append((sum(steps), after, options, count))

    if not candidates:
        print("No supported upgrade reaches the target within these two options.")
        return

    cost, after, options, count = min(candidates)
    print(f"Smallest qualifying upgrade costs {cost} rating "
          f"{'step' if cost == 1 else 'steps'}.")
    for field, old, new in zip(LEVERS, current, options):
        if old != new:
            print(f"  Raise {RATINGS[field].lower()} from {LEVELS[old]} to {LEVELS[new]}.")
    print(f"With that setup, estimate {after * scale:,.2f} {unit} from {count} projects.")


def main():
    projects = [
        (record, {field: value.strip() if isinstance(value, str) else value
                  for field, value in row.items()})
        for record, row in read_moot(DATA) if row[SIZE] is not None and row[SIZE] > 0
    ]
    Random(42).shuffle(projects)
    panel = projects[:PANEL_SIZE]
    history = [row for _, row in projects[PANEL_SIZE:]]
    groups = defaultdict(lambda: defaultdict(list))
    for row in history:
        if row["cplx"] in LEVELS and all(level in LEVELS for level in setup(row)):
            groups[row["cplx"]][setup(row)].append(row)

    (budget_rate, _), _ = benchmarks(history)
    defect_limit = quantiles(
        [row[BUGS] / row[SIZE] for row in history if row[BUGS] is not None],
        method="inclusive",
    )[0]

    print(f"The archive supplies {len(panel)} example projects and {len(history)} separate "
          "comparison projects. Record numbers start after the CSV header.")
    print("Each estimate uses the middle rate from three to five projects closest in code "
          "size with the same complexity and the setup being evaluated.")
    print("Code size and complexity stay fixed. Each step up in process maturity or "
          "programmer capability counts equally because the archive has no upgrade prices.")
    print("These comparisons show how similar projects performed. Savings and defect "
          "reductions would need to be checked on the actual project.")

    print("\n1. What is the smallest change that brings the proposal within budget?")
    print("The example is the largest estimated overrun with enough peers. The budget "
          "stands in for an approved cap and uses the historical median staffing rate.")
    show_fix(panel, groups, EFFORT, budget_rate)

    print("\n2. What is the cheapest change that brings defects in line with the best teams?")
    print("The archive has no team IDs. The example is the qualifying project with the "
          "highest recorded defect rate. The goal is the cutoff for the best quarter "
          "of the comparison projects by defects per 1,000 lines.")
    show_fix(panel, groups, BUGS, defect_limit)


if __name__ == "__main__":
    main()
