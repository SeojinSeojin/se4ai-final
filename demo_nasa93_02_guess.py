"""Estimate effort and defects for a proposal with no project details yet."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    outcomes = {"Effort-": [], "Defects-": []}
    with data_path.open(newline="", encoding="utf-8") as source:
        for project in csv.DictReader(source):
            for column, values in outcomes.items():
                value = project[column].strip()
                if value != "?":
                    values.append(float(value))

    effort = outcomes["Effort-"]
    defects = outcomes["Defects-"]
    effort_low, _, effort_high = quantiles(effort, method="inclusive")
    defects_low, _, defects_high = quantiles(defects, method="inclusive")

    print("With no size or other details for the proposal, use these historical medians as starting estimates.")
    print(f"Budget {math.ceil(median(effort)):,} staff-months. The middle half of the "
          f"{len(effort)} historical effort records spans about {effort_low:,.0f}–{effort_high:,.0f} staff-months.")
    print(f"Plan for about {median(defects):,.0f} defects. The middle half of the "
          f"{len(defects)} historical defect records spans about {defects_low:,.0f}–{defects_high:,.0f} defects.")
    print("QA staffing also depends on the testing window and how many defects a tester can handle in that time.")


if __name__ == "__main__":
    main()
