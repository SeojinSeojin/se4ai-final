"""Find a scope reduction and a process change using NASA93 project records."""

from collections import defaultdict
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers
from demo_nasa93_04_flow import complete, estimates
from demo_nasa93_05_blame import RATINGS
from demo_nasa93_07_choose import EFFORT_CAP, FILES_PER_SETUP, FLIGHT_SIZE, setup_name


DEFECT_CAP = 5000


def fix_budget(history):
    print("1. What is the smallest scope cut that brings the proposal within budget?")
    effort, defects = estimates(FLIGHT_SIZE, history)
    print(f"The example proposal is {FLIGHT_SIZE:,} thousand lines. The ten closest "
          f"completed projects by size give estimates of {effort:,.1f} staff-months "
          f"and {defects:,.0f} defects, against limits of {EFFORT_CAP:,} and {DEFECT_CAP:,}.")
    for size in range(FLIGHT_SIZE, 0, -1):
        effort, defects = estimates(size, history)
        if effort <= EFFORT_CAP and defects <= DEFECT_CAP:
            cut = FLIGHT_SIZE - size
            print(f"Defer {cut:,} thousand lines and deliver {size:,} thousand in this "
                  f"release. The revised estimate is {effort:,.1f} staff-months "
                  f"and about {defects:,.0f} defects.")
            print("This is the smallest cut tested in steps of one thousand lines "
                  "that meets both limits. The records give a scope target for the release.")
            return
    print("No tested release size meets both limits.")


def fix_defects(history):
    print("\n2. What is the cheapest change that matches the lowest-defect teams?")
    lower, upper = FLIGHT_SIZE // 2, FLIGHT_SIZE * 2
    groups = defaultdict(list)
    for row in history:
        setup = row["team"], row["pmat"]
        if lower <= row[SIZE] <= upper and all(rating in RATINGS for rating in setup):
            groups[setup].append(row)

    outcomes = {
        setup: (median(row[DEFECTS] / row[SIZE] for row in rows),
                median(row[EFFORT] / row[SIZE] for row in rows))
        for setup, rows in groups.items() if len(rows) >= FILES_PER_SETUP
    }
    if len(outcomes) < 2:
        print("Too few comparable setups to estimate a change.")
        return

    baseline = max(outcomes, key=lambda setup: outcomes[setup][0])
    target = min(density for density, _ in outcomes.values())
    print(f"Use the highest-defect setup as a stand-in for the team. Compare projects "
          f"of {lower:,} to {upper:,} thousand lines by their median defects and staff-months "
          "per thousand lines.")
    for setup, (density, effort) in sorted(outcomes.items(), key=lambda item: item[1]):
        print(f"  {setup_name(setup).capitalize()} ({len(groups[setup])} projects) "
              f"recorded {density:.1f} defects and {effort:.2f} staff-months per thousand lines.")

    options = [setup for setup, (density, _) in outcomes.items()
               if setup != baseline and setup[0] == baseline[0] and density <= target]
    if not options:
        print("The records show no process maturity change at the same team cohesion "
              "that reaches the lowest observed defect rate.")
        return

    best = min(options, key=lambda setup: outcomes[setup][1])
    print(f"Raise process maturity from {RATINGS[baseline[1]]} to {RATINGS[best[1]]}. "
          f"Comparable projects at that rating recorded {outcomes[best][0]:.1f} defects "
          f"per thousand lines, down from {outcomes[baseline][0]:.1f} in the stand-in group.")
    print("The cost comparison uses historical delivery effort. The cost of changing "
          "the team's process is unknown, and the records show an association.")


def main():
    history = [row for _, row in read_customers(DATA) if complete(row)]
    fix_budget(history)
    fix_defects(history)


if __name__ == "__main__":
    main()
