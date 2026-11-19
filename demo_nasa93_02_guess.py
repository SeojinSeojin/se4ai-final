"""Estimate project effort and defects when no project details are available."""

import csv
from pathlib import Path
from statistics import median, quantiles


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    outcomes = {"Effort-": [], "Defects-": []}
    with data_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            for column, values in outcomes.items():
                value = row[column].strip()
                if value and value != "?":
                    values.append(float(value))

    effort = outcomes["Effort-"]
    defects = outcomes["Defects-"]
    effort_low, _, effort_high = quantiles(effort, method="inclusive")
    defects_low, _, defects_high = quantiles(defects, method="inclusive")

    print("No size or other details were supplied for the proposed project.")
    print("These starting estimates use the medians of past NASA projects.")
    print(f"Budget about {median(effort):,.0f} staff-months.")
    print(f"The middle half of {len(effort)} past effort values ranged from "
          f"{effort_low:,.0f} to {effort_high:,.0f} staff-months.")
    print(f"QA should plan for about {median(defects):,.0f} defects.")
    print(f"The middle half of {len(defects)} past defect counts ranged from "
          f"{defects_low:,.0f} to {defects_high:,.0f} defects.")
    print("Tester headcount also depends on the QA schedule and how many "
          "defects each tester can handle in that time.")


if __name__ == "__main__":
    main()
