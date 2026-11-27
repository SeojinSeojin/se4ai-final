"""Compare observed NASA93 team and process setups with a small outcome review."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, GOALS, SIZE, read_moot
from demo_nasa93_05_blame import LEVELS

FILES_PER_SETUP = 5
MIN_FLIGHT_FILES = 2
BUDGET_MULTIPLIER = 1.2


def rating(row, key):
    return (row[key] or "").strip()


def setup_name(setup):
    team, maturity = setup
    return f"{LEVELS[team].capitalize()} team cohesion and {LEVELS[maturity]} process maturity"


def summarize(groups):
    return {
        setup: (median(row[SIZE] for row in rows),
                median(row[EFFORT] / row[SIZE] for row in rows),
                median(row[DEFECTS] / row[SIZE] for row in rows))
        for setup, rows in groups.items() if rows
    }


def show(setup, summary, count):
    size, effort, defects = summary
    projects = "project" if count == 1 else "projects"
    print(f"- {setup_name(setup)} ({count} {projects}) — "
          f"median size {size:g} thousand lines, {effort:.2f} staff-months "
          f"and {defects:.2f} estimated defects per thousand lines.")


def main():
    projects = list(read_moot(DATA))
    Random(42).shuffle(projects)
    sample, critical = defaultdict(list), defaultdict(list)
    reviewed = set()
    for index, row in enumerate(projects):
        setup = rating(row, "team"), rating(row, "pmat")
        if any(level not in LEVELS for level in setup):
            continue
        general = len(sample[setup]) < FILES_PER_SETUP
        flight = rating(row, "rely") in {"vh", "xh"}
        if not (general or flight):
            continue
        reviewed.add(index)
        if any(row[key] is None for key in GOALS) or row[SIZE] <= 0:
            continue
        if general:
            sample[setup].append(row)
        if flight:
            critical[setup].append(row)

    print("Which team and process setup gives the best overall results?")
    print(f"Used outcomes from up to {FILES_PER_SETUP} randomly selected projects per setup. "
          f"The two comparisons together checked outcomes in {len(reviewed)} of "
          f"{len(projects)} project records. The CSV supplied the setup and reliability ratings.")
    if len({setup[0] for setup in sample}) == 1:
        print("Team cohesion had the same rating across the available setups.")
    overall = summarize(sample)
    for setup, summary in sorted(overall.items()):
        show(setup, summary, len(sample[setup]))
    if overall:
        # Give each goal equal weight by ranking setups on each median.
        def rank_score(setup):
            size, effort, defects = overall[setup]
            return sum((other_size > size) + (other_effort < effort) + (other_defects < defects)
                       for other_size, other_effort, other_defects in overall.values())

        best = min(overall, key=lambda setup: (rank_score(setup), overall[setup][2]))
        print(f"Start with {setup_name(best).lower()}. We gave equal weight to ranks "
              "for larger delivered size, lower effort per thousand lines, and fewer "
              "estimated defects per thousand lines. Defects break ties.")
    else:
        print("No complete outcomes were available for the overall comparison.")

    print("\nWhich setup should we use for a failure-intolerant flight project?")
    print("We use projects rated very high or extra high for required reliability "
          "as flight analogues. Effort and defects are compared at a common code size.")
    if not critical:
        print("No complete outcomes were available for the flight comparison.")
        return

    budget = BUDGET_MULTIPLIER * median(
        row[EFFORT] / row[SIZE] for rows in critical.values() for row in rows
    )
    flight_summary = summarize(critical)
    print(f"With no proposed size or approved budget, use a planning ceiling of "
          f"{budget:.2f} staff-months per thousand lines, or 120% of the median "
          "for these reliability-rated projects.")
    for setup, summary in sorted(flight_summary.items()):
        show(setup, summary, len(critical[setup]))
    feasible = [
        setup for setup, (_, effort, _) in flight_summary.items()
        if len(critical[setup]) >= MIN_FLIGHT_FILES and effort <= budget
    ]
    print(f"A flight recommendation requires at least {MIN_FLIGHT_FILES} precedents "
          "and median effort within the ceiling.")
    if feasible:
        best = min(feasible, key=lambda setup: (flight_summary[setup][2],
                                                flight_summary[setup][1]))
        _, effort, defects = flight_summary[best]
        print(f"Choose {setup_name(best).lower()} for planning. It has the lowest "
              f"estimated defect rate among qualifying setups ({defects:.2f} per thousand "
              f"lines) at {effort:.2f} staff-months per thousand lines.")
    else:
        print("The reviewed precedents support no setup within the planning ceiling.")

    print("Defect figures are expert estimates. These small historical comparisons "
          "show associations and give planning estimates with uncertain outcomes.")


if __name__ == "__main__":
    main()
