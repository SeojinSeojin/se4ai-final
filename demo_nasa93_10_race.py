"""Compare NASA93 effort estimates and staffing rules on historical projects."""

from collections import defaultdict
from math import isfinite, log
from statistics import mean, median

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, EFFORT, SIZE, load_moot
from demo_nasa93_04_flow import NEIGHBORS, OUTCOMES, planning_model
from demo_nasa93_05_blame import RATINGS
from demo_nasa93_07_choose import MIN_PROJECTS, rates

RANK = {rating: rank for rank, rating in enumerate(RATINGS)}
CONTEXT = ("log_size", "cplx", "rely")
STAFFING = ("acap", "pcap")
TOP = ("vh", "vh")


def effort_race(projects):
    print("Does our effort estimate beat using code size alone?")
    if len(projects) <= NEIGHBORS:
        print("Too few projects to compare the estimates.")
        return
    errors = [[], [], []]
    for test in projects:
        history = [row for row in projects if row is not test]
        size_only, benchmarks = planning_model(history)
        closest = find_neighbors(history, CONTEXT, neighbors=NEIGHBORS)
        estimates = (
            test[SIZE] * median(row[EFFORT] / row[SIZE] for row in closest(test)),
            size_only(test)[0],
            test[SIZE] * benchmarks[0],
        )
        for series, estimate in zip(errors, estimates):
            series.append(abs(estimate - test[EFFORT]))

    advice, size_only, fixed_rate = map(mean, errors)
    print(f"Average miss across {len(projects)} projects, each estimated from the others:")
    print(f"  Size, complexity and required reliability: {advice:,.1f} staff-months")
    print(f"  Ten closest projects by code size alone: {size_only:,.1f} staff-months")
    print(f"  Code size times a typical effort per 1,000 lines: {fixed_rate:,.1f} staff-months")
    for label, baseline in (("the size-only peer estimate", size_only),
                            ("the fixed rate per 1,000 lines", fixed_rate)):
        if advice == baseline:
            print(f"Our estimate tied {label}.")
        else:
            result = "Yes" if advice < baseline else "No"
            direction = "smaller" if advice < baseline else "larger"
            print(f"{result} against {label}. The average miss was "
                  f"{abs(advice - baseline):,.1f} staff-months {direction}.")


def staffing_race(projects):
    print("\nIs the advice better than always assigning top-rated people?")
    groups = defaultdict(list)
    for row in projects:
        setup = tuple(row.get(key, "").strip() for key in STAFFING)
        if all(grade in RANK for grade in setup):
            groups[setup].append(row)
    supported = {setup: rows for setup, rows in groups.items() if len(rows) > MIN_PROJECTS}
    if TOP not in supported or len(supported) < 2:
        print("Too few projects with comparable staffing records to check both rules.")
        return

    results = []
    for top in supported[TOP]:
        # Reserve one observed outcome per staffing option before making the choice.
        reserved = {
            setup: top if setup == TOP else find_neighbors(rows, CONTEXT, neighbors=1)(top)[0]
            for setup, rows in supported.items()
        }
        predictions = {}
        for setup, rows in supported.items():
            history = [row for row in rows if row is not reserved[setup]]
            peers = find_neighbors(history, CONTEXT, neighbors=NEIGHBORS)(top)
            predictions[setup] = rates(peers)

        # Both outcomes receive equal weight relative to the top-staffing forecasts.
        reference = predictions[TOP]
        chosen = min(predictions, key=lambda setup: sum(
            value / (baseline or 1) for value, baseline in zip(predictions[setup], reference)
        ))
        results.append((rates([reserved[chosen]]), rates([top]), chosen == TOP))

    advice, baseline, same = zip(*results)
    advised_effort, advised_defects = map(mean, zip(*advice))
    top_effort, top_defects = map(mean, zip(*baseline))
    print(f"Top-rated means very high for both analysts and programmers. We found "
          f"{len(results)} such projects. The advice also picked top staffing in {sum(same)} cases.")
    print("For each case, we set aside its closest historical example for each staffing option "
          "by size, complexity and required reliability. The advice used the remaining "
          "examples to pick a staffing option, giving effort and defects equal weight "
          "relative to their forecasts under top staffing.")
    print("Average recorded outcomes per 1,000 lines in the reserved examples")
    print(f"  Staffing advice: {advised_effort:,.2f} staff-months and {advised_defects:,.2f} defects")
    print(f"  Always top-rated: {top_effort:,.2f} staff-months and {top_defects:,.2f} defects")
    for label, advised, always_top in (
        ("effort", advised_effort, top_effort), ("defects", advised_defects, top_defects)
    ):
        result = "lower" if advised < always_top else "higher" if advised > always_top else "the same"
        print(f"Recorded {label} under the advice was {result}.")
    if (advised_effort - top_effort) * (advised_defects - top_defects) < 0:
        print("Neither rule came out ahead on both budget and quality.")
    print("This small comparison can reuse historical examples across cases. Differences between "
          "projects could explain the results, so the check cannot establish what changing "
          "staffing would do on a new project.")


def main():
    projects = []
    for _, row in load_moot(DATA):
        if any(key not in row or not isfinite(row[key]) or row[key] < 0
               for key in (SIZE, *OUTCOMES)) or row[SIZE] == 0:
            continue
        row["log_size"] = log(row[SIZE])
        for key in CONTEXT[1:]:
            grade = RANK.get(row.pop(key, "").strip())
            if grade is not None:
                row[key] = grade
        projects.append(row)
    effort_race(projects)
    staffing_race(projects)


if __name__ == "__main__":
    main()
