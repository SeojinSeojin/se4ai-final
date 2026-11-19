"""Compare NASA team and process setups with a limited review of past outcomes."""

from collections import defaultdict
from statistics import median

from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE, read_customers
from demo_nasa93_04_flow import LIMITS_PER_KLOC
from demo_nasa93_05_blame import RATINGS


PLANNED_SIZE = 25  # Thousands of lines, matching the earlier budget review.
FILES_PER_SETUP = 5
MIN_FILES = 3
HIGH_RELIABILITY = {"h", "vh", "xh"}


def summarize(groups, reviewed):
    results = []
    for setup, projects in groups.items():
        closest = sorted(projects, key=lambda project: abs(project[1][SIZE] - PLANNED_SIZE))
        sample = closest[:FILES_PER_SETUP]
        reviewed.update(line for line, _ in sample)
        outcomes = [
            (PLANNED_SIZE * row[EFFORT] / row[SIZE], PLANNED_SIZE * row[BUGS] / row[SIZE])
            for _, row in sample if row[EFFORT] is not None and row[BUGS] is not None
        ]
        if len(outcomes) >= MIN_FILES:
            efforts, defects = zip(*outcomes)
            results.append((setup, median(efforts), median(defects), efforts))
    return results


def describe(result, budget):
    (team, maturity), effort, defects, efforts = result
    print(f"  Choose {RATINGS.get(team, team)} team cohesion and "
          f"{RATINGS.get(maturity, maturity)} process maturity.")
    print(f"  For {PLANNED_SIZE:,},000 lines, the historical medians imply "
          f"{effort:,.1f} staff-months and {defects:,.0f} recorded defects.")
    over = sum(value > budget for value in efforts)
    print(f"  At this size, {over} of {len(efforts)} sampled projects would exceed "
          f"the {budget:,.0f} staff-month cap if their effort per 1,000 lines held.")


def main():
    records = list(read_customers(DATA))
    general, flight = defaultdict(list), defaultdict(list)
    for line, row in records:
        setup = tuple((row[name] or "").strip() for name in ("team", "pmat"))
        if row[SIZE] is None or row[SIZE] <= 0 or any(level in ("", "?") for level in setup):
            continue
        general[setup].append((line, row))
        if (row["rely"] or "").strip() in HIGH_RELIABILITY:
            flight[setup].append((line, row))

    reviewed = set()
    general_results = summarize(general, reviewed)
    flight_results = summarize(flight, reviewed)
    budget, defect_reference = (rate * PLANNED_SIZE for rate in LIMITS_PER_KLOC)
    print(f"Used effort and defect outcomes from {len(reviewed)} of {len(records)} "
          "historical project files across both decisions.")
    print(f"For each setup and decision, checked up to {FILES_PER_SETUP} files closest "
          f"to {PLANNED_SIZE:,},000 delivered lines and required {MIN_FILES} complete outcomes.")
    if len({team for team, _ in general}) == 1:
        print("All comparable setups have the same team cohesion rating, "
              "so the comparison is between process maturity levels.")

    print("\n1. Best balance of staff time and defects")
    if general_results:
        print(f"  Staff time and defects count equally relative to the planning "
              f"benchmarks of {budget:,.0f} staff-months and {defect_reference:,.0f} defects.")
        best = min(general_results, key=lambda result: result[1] / budget
                   + result[2] / defect_reference)
        describe(best, budget)
    else:
        print("  Too few complete files per setup to make a choice.")

    print("\n2. Fewest defects within budget for the new flight project")
    print("  Used projects with high or higher reliability requirements as the "
          "closest available comparison for flight software.")
    affordable = [result for result in flight_results if result[1] <= budget]
    if affordable:
        describe(min(affordable, key=lambda result: (result[2], result[1])), budget)
    else:
        print(f"  No setup with enough evidence has a median estimate within "
              f"the {budget:,.0f} staff-month cap.")
    print("  These small samples give planning estimates. Flight approval still "
          "depends on project-specific verification and a budget review.")


if __name__ == "__main__":
    main()
