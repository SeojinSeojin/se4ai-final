"""Estimate planning baselines from historical NASA software projects."""

import csv
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"


def read_outcomes():
    outcomes = {"Effort-": [], "Defects-": []}
    with DATA.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            for name, values in outcomes.items():
                value = row[name].strip()
                if value != "?":
                    values.append(float(value))
    return outcomes


def print_range(values, unit):
    lower, _, upper = quantiles(values, n=4, method="inclusive")
    print(f"  Middle half of {len(values)} historical projects: "
          f"about {lower:,.0f} to {upper:,.0f} {unit}.")


def main():
    outcomes = read_outcomes()
    effort = outcomes["Effort-"]
    defects = outcomes["Defects-"]
    print("With no details about the proposed project, these starting estimates "
          "use the historical medians.")
    print(f"Budget about {median(effort):,.0f} staff-months.")
    print_range(effort, "staff-months")
    print(f"QA should plan for about {median(defects):,.0f} defects.")
    print_range(defects, "defects")
    print("Tester headcount also depends on the QA schedule and how much work "
          "each tester can handle.")


if __name__ == "__main__":
    main()
