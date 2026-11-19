"""Choose NASA staffing and process setups from a small historical sample."""

from collections import defaultdict
from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import FACTORS, RATINGS

FILE_BUDGET = 20
SETUP = ("team", "pmat")
MIN_PROJECTS = 2


def rates(projects):
    return tuple(median(row[key] / row[SIZE] for row in projects) for key in OUTCOMES)


def options(projects):
    groups = defaultdict(list)
    for row in projects:
        groups[tuple(row[key].strip() for key in SETUP)].append(row)
    return [(setup, len(rows), *rates(rows)) for setup, rows in groups.items()
            if len(rows) >= MIN_PROJECTS]


def show(choice):
    setup, count, effort, defects = choice
    description = " and ".join(f"{RATINGS[rating]} {FACTORS[key].lower()}"
                               for key, rating in zip(SETUP, setup))
    print(f"Choose {description}.")
    print(f"Across {count} matching projects, the median rates were {effort:.2f} staff-months "
          f"and {defects:.2f} recorded defects per 1,000 lines of code.")


def main():
    projects = list(load_moot(DATA))
    Random(42).shuffle(projects)
    sample = projects[:FILE_BUDGET]
    history = [row for _, row in sample if row.get(SIZE, 0) > 0
               and all(key in row for key in OUTCOMES)
               and all(row.get(key, "").strip() in RATINGS for key in SETUP)]
    print(f"This replay uses outcomes from {len(sample)} of {len(projects)} randomly selected "
          f"project files ({len(history)} usable) for both decisions.")
    print(f"Each setup needs at least {MIN_PROJECTS} matching projects.")

    print("\nWhich setup gives the best overall results?")
    choices = options(history)
    if choices:
        effort_baseline, defect_baseline = rates(history)
        show(min(choices, key=lambda choice:
                 choice[2] / (effort_baseline or 1) + choice[3] / (defect_baseline or 1)))
        print("The ranking gives equal weight to effort and defects relative to their "
              "sample medians, per 1,000 lines delivered.")
    else:
        print("Too few comparable files to choose a setup.")

    print("\nWhich setup should we budget for on the new flight project?")
    critical = [row for row in history if row.get("rely", "").strip() in ("h", "vh", "xh")]
    print("This comparison uses projects with high or higher required reliability as flight analogues.")
    if critical:
        cap, _ = rates(critical)
        print(f"With no approved budget supplied, the spending limit is the analogue median "
              f"of {cap:.2f} staff-months per 1,000 lines. Multiply by planned size in "
              "thousands of lines for the staffing budget.")
        affordable = [choice for choice in options(critical) if choice[2] <= cap]
        if affordable:
            show(min(affordable, key=lambda choice: (choice[3], choice[2])))
            print("This setup had the lowest median defect rate among those within the spending limit.")
        else:
            print("The reviewed files provide no qualifying setup within the spending limit.")
    else:
        print("The reviewed files contain no usable high-reliability projects.")
    print("These historical rates are planning estimates. Flight readiness requires separate verification.")


if __name__ == "__main__":
    main()
