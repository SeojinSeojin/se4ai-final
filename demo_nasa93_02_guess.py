"""Estimate effort and defects for a proposal with no project details yet."""

import csv
from math import ceil
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
EFFORT = "Effort-"
DEFECTS = "Defects-"


def read_outcomes():
    outcomes = {EFFORT: [], DEFECTS: []}
    with DATA.open(newline="", encoding="utf-8") as source:
        for project in csv.DictReader(source):
            for column, values in outcomes.items():
                value = project[column].strip()
                if value != "?":
                    values.append(float(value))
    return outcomes


def describe_history(values, unit):
    lower, _, upper = quantiles(values, method="inclusive")
    print(f"  Middle 50% of {len(values)} recorded values: "
          f"about {lower:,.0f} to {upper:,.0f} {unit}.")


def main():
    outcomes = read_outcomes()
    effort = outcomes[EFFORT]
    defects = outcomes[DEFECTS]

    print("Initial planning estimates from NASA project records")
    print("No details were supplied for the new project, so each estimate "
          "uses the historical median.")
    print(f"Budget {ceil(median(effort)):,} staff-months as a starting point.")
    describe_history(effort, "staff-months")
    print(f"QA should plan for about {median(defects):,.0f} defects.")
    describe_history(defects, "defects")
    print("To turn the defect estimate into a tester headcount, QA also "
          "needs the testing window and expected workload per tester.")


if __name__ == "__main__":
    main()
